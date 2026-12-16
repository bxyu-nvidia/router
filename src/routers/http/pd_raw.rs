// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Preserve chat payloads while forwarding small engine capture metadata.

use std::{
    collections::BTreeMap,
    ops::{Deref, DerefMut},
    sync::Arc,
};

use super::pd_types::error_chain;
use axum::{body::Body, response::Response};
use serde::{ser::SerializeMap, Serialize, Serializer};
use serde_json::{json, value::RawValue, Value};

type RawObject<'a> = BTreeMap<String, &'a RawValue>;

/// Only coordination fields are materialized. Clones share opaque request data.
#[derive(Clone, Debug)]
pub(crate) struct PdRequest {
    controls: Value,
    opaque: BTreeMap<String, Arc<RawValue>>,
    pub managed: bool,
}

impl From<Value> for PdRequest {
    fn from(controls: Value) -> Self {
        Self {
            controls,
            opaque: BTreeMap::new(),
            managed: false,
        }
    }
}

impl Deref for PdRequest {
    type Target = Value;
    fn deref(&self) -> &Value {
        &self.controls
    }
}

impl DerefMut for PdRequest {
    fn deref_mut(&mut self) -> &mut Value {
        &mut self.controls
    }
}

impl Serialize for PdRequest {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if !self.managed {
            return self.controls.serialize(serializer);
        }
        // Retain sorted field order used by the cache-aware routing policy.
        let controls = self
            .controls
            .as_object()
            .expect("managed request is an object");
        let mut keys: Vec<&String> = controls.keys().chain(self.opaque.keys()).collect();
        keys.sort_unstable();
        let mut map = serializer.serialize_map(Some(keys.len()))?;
        for key in keys {
            if let Some(value) = controls.get(key) {
                map.serialize_entry(key, value)?;
            } else {
                map.serialize_entry(key, self.opaque[key].as_ref())?;
            }
        }
        map.end()
    }
}

impl PdRequest {
    pub fn managed(bytes: &[u8]) -> Result<Self, serde_json::Error> {
        let fields: RawObject<'_> = serde_json::from_slice(bytes)?;
        let mut request = Self {
            controls: json!({}),
            opaque: BTreeMap::new(),
            managed: true,
        };
        for (key, value) in fields {
            match key.as_str() {
                "stream"
                | "stream_options"
                | "max_tokens"
                | "max_completion_tokens"
                | "min_tokens"
                | "n"
                | "best_of"
                | "include_reasoning"
                | "logprobs"
                | "echo"
                | "nemo_rl_capture"
                | "routed_experts_prompt_start"
                | "return_token_ids"
                | "kv_transfer_params" => {
                    request.controls[key] = serde_json::from_str(value.get())?;
                }
                _ => {
                    request.opaque.insert(key, Arc::from(value.to_owned()));
                }
            }
        }
        Ok(request)
    }

    pub fn validate_capture(&self, path: &str, sequential_nixl: bool) -> Result<(), String> {
        if !self.managed {
            return Ok(());
        }
        if path != "/v1/chat/completions"
            || self.get("stream").and_then(Value::as_bool) == Some(true)
        {
            return Err("Managed capture requires non-streaming chat completions".into());
        }
        if !sequential_nixl {
            return Err("Engine capture requires sequential NIXL dispatch".into());
        }
        Ok(())
    }

    /// Managed prefill returns only KV coordination and an acknowledged TQ key.
    pub fn prefill(&self, bytes: &[u8]) -> Result<Value, String> {
        if !self.managed {
            return serde_json::from_slice(bytes).map_err(|e| format!("Invalid prefill JSON: {e}"));
        }
        let fields: RawObject<'_> =
            serde_json::from_slice(bytes).map_err(|e| format!("Invalid prefill JSON: {e}"))?;
        let mut controls = json!({});
        if let Some(params) = fields.get("kv_transfer_params") {
            controls["kv_transfer_params"] =
                serde_json::from_str(params.get()).map_err(|e| e.to_string())?;
        }
        Ok(controls)
    }
}

pub(crate) fn is_capture_parent_rejection(response: &reqwest::Response) -> bool {
    response.status() == reqwest::StatusCode::INTERNAL_SERVER_ERROR
        && response
            .headers()
            .get("x-vllm-capture-error")
            .is_some_and(|value| value == "capture_parent_missing")
}

pub(crate) async fn forward_capture_parent_rejection(
    response: reqwest::Response,
) -> Result<Response, String> {
    let mut response = forward_response(response).await?;
    response
        .extensions_mut()
        .insert(crate::pd_admission::RequestScopedFailure);
    Ok(response)
}

/// Buffer a non-streaming response without decoding its JSON. Managed capture
/// only supports non-streaming calls. Reading upstream to EOF here makes their
/// admission lifetime independent of downstream backpressure: the admission
/// bridge queues one Bytes chunk, then releases the guard before client delivery.
/// Do not use this helper for SSE responses, which retain streaming semantics.
pub(crate) async fn forward_response(response: reqwest::Response) -> Result<Response, String> {
    let mut builder = Response::builder().status(response.status());
    for (name, value) in response.headers() {
        if name != "content-length" && name != "transfer-encoding" && name != "content-encoding" {
            builder = builder.header(name, value);
        }
    }
    let bytes = response
        .bytes()
        .await
        .map_err(|error| format!("Failed to read PD response body: {}", error_chain(&error)))?;
    builder.body(Body::from(bytes)).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn response_forwarding_waits_for_upstream_eof_without_parsing_json() {
        use bytes::Bytes;
        use futures_util::StreamExt;
        use tokio::sync::mpsc;
        use tokio_stream::wrappers::ReceiverStream;

        let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(2);
        let upstream = reqwest::Response::from(
            http::Response::builder()
                .status(400)
                .header("x-vllm-capture-error", "test")
                .body(reqwest::Body::wrap_stream(ReceiverStream::new(rx)))
                .unwrap(),
        );
        let response = forward_response(upstream);
        tokio::pin!(response);
        assert!(futures::poll!(&mut response).is_pending());
        let raw = Bytes::from_static(br#"{"duplicate":1,"duplicate":2.0000000000000000001}"#);
        tx.send(Ok(raw.clone())).await.unwrap();
        // Even after all known bytes, the guard must wait for upstream EOF.
        assert!(futures::poll!(&mut response).is_pending());
        drop(tx);
        let response = response.await.unwrap();
        assert_eq!(response.status(), 400);
        assert_eq!(response.headers()["x-vllm-capture-error"], "test");
        let mut body = response.into_body().into_data_stream();
        // One opaque chunk cannot fill the admission bridge's bounded queue.
        assert_eq!(body.next().await.unwrap().unwrap(), raw);
        assert!(body.next().await.is_none());
    }

    #[tokio::test]
    async fn response_forwarding_preserves_upstream_body_failure() {
        use bytes::Bytes;
        let chunks = vec![
            Ok(Bytes::from_static(b"partial")),
            Err(std::io::Error::other("upstream body disconnected")),
        ];
        let upstream = reqwest::Response::from(http::Response::new(reqwest::Body::wrap_stream(
            futures_util::stream::iter(chunks),
        )));
        let error = forward_response(upstream).await.unwrap_err();
        assert!(error.contains("Failed to read PD response body"));
        assert!(error.contains("upstream body disconnected"), "{error}");
    }

    #[test]
    fn engine_capture_passes_only_prefill_key_to_decode() {
        let request = PdRequest::managed(br#"{"messages":[],"nemo_rl_capture":{}}"#).unwrap();
        assert!(request
            .validate_capture("/v1/chat/completions", false)
            .is_err());
        let prefill = request.prefill(br#"{"choices":[{"message":{"content":"ignored"}}],"kv_transfer_params":{"remote_num_tokens":4,"nemo_rl_prefill_key":"opaque"}}"#).unwrap();
        let mut decode = request;
        super::super::pd_capture::prepare_decode(&mut decode, &prefill).unwrap();
        assert_eq!(decode["nemo_rl_capture"]["prefill_key"], "opaque");
        assert_eq!(decode["nemo_rl_capture"]["phase"], "decode");
        assert!(decode.get("nemo_rl_pd_capture").is_none());
        assert!(super::super::pd_capture::prepare_decode(&mut decode, &json!({})).is_err());
    }

    #[test]
    fn managed_request_shares_opaque_arrays_and_preserves_wire_values() {
        let tokens = format!("[{}]", vec!["12345"; 100_000].join(", "));
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":"x"}}],"required_prefix_token_ids":{tokens},"stream":false,"max_tokens":1000,"min_tokens":4,"unknown_extension":{{"number":1.00000000000000000001}}}}"#
        );
        let mut request = PdRequest::managed(body.as_bytes()).unwrap();
        assert!(request.controls.get("required_prefix_token_ids").is_none());
        let copy = request.clone();
        assert!(Arc::ptr_eq(
            &request.opaque["required_prefix_token_ids"],
            &copy.opaque["required_prefix_token_ids"]
        ));
        request["max_tokens"] = json!(1);
        let encoded = serde_json::to_string(&request).unwrap();
        assert!(encoded.contains(&tokens));
        assert!(encoded.contains("1.00000000000000000001"));
        let decoded: Value = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded["max_tokens"], 1);
        assert_eq!(decoded["messages"][0]["content"], "x");
        assert_eq!(
            decoded["required_prefix_token_ids"]
                .as_array()
                .unwrap()
                .len(),
            100_000
        );
    }

    #[test]
    fn capture_context_survives_both_legs_without_changing_kv_or_prefix() {
        let body = br#"{"required_prefix_token_ids":[1,2,3],"vllm_xargs":{"extension":42},"kv_transfer_params":{"remote_num_tokens":2},"nemo_rl_capture":{"version":1,"admission":{"model_call_id":"call","prev_len":3,"staging_chain":["parent"]},"weight_version":7,"phase":"decode","top_logprobs":8,"routed_experts":true}}"#;
        let original = PdRequest::managed(body).unwrap();
        for phase in ["prefill", "decode"] {
            let mut request = original.clone();
            if phase == "prefill" {
                super::super::pd_capture::prepare_prefill(&mut request);
            } else {
                super::super::pd_capture::prepare_decode(
                    &mut request,
                    &json!({"kv_transfer_params":{"nemo_rl_prefill_key":"key"}}),
                )
                .unwrap();
            }
            let encoded = serde_json::to_value(request).unwrap();
            assert_eq!(encoded["nemo_rl_capture"]["phase"], phase);
            assert_eq!(encoded["nemo_rl_capture"]["weight_version"], 7);
            assert_eq!(
                encoded["nemo_rl_capture"]["admission"]["staging_chain"],
                json!(["parent"])
            );
            assert_eq!(encoded["required_prefix_token_ids"], json!([1, 2, 3]));
            assert_eq!(encoded["vllm_xargs"]["extension"], 42);
            assert_eq!(encoded["kv_transfer_params"]["remote_num_tokens"], 2);
        }
        assert_eq!(original["nemo_rl_capture"]["phase"], "decode");
    }

    #[test]
    fn managed_capture_rejects_streaming_and_unsupported_connector() {
        let request = PdRequest::managed(br#"{"stream":true}"#).unwrap();
        assert!(request
            .validate_capture("/v1/chat/completions", true)
            .is_err());
        let request = PdRequest::managed(br#"{"nemo_rl_capture":{}}"#).unwrap();
        assert!(request
            .validate_capture("/v1/chat/completions", false)
            .is_err());
    }
}
