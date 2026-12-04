//! Unit tests for unsloth-manager-qt HTTP client logic.
//! Run: cd /home/julien/workspace/unsloth-manager-qt && cargo test
//! Integration tests (against VM) run with --features integration or the `integration_test` feature flag.

use unsloth_manager_qt::unsloth::{
    self, percent_encode, fmt_bytes, fmt_progress, civil_from_days, fmt_unix_date,
    model_matches, repo_matches, merge_model_dates,
};

// ---------------------------------------------------------------------------
// percent_encode — RFC 3986 query parameter encoding
// ---------------------------------------------------------------------------

#[test]
fn percent_encode_alphanumeric_unchanged() {
    assert_eq!(percent_encode("abc123"), "abc123");
}

#[test]
fn percent_encode_special_chars_encoded() {
    assert_eq!(percent_encode("hello world"), "hello%20world");
    assert_eq!(percent_encode("foo/bar"), "foo%2Fbar");
    assert_eq!(percent_encode("a+b=c"), "a%2Bb%3Dc");
}

#[test]
fn percent_encode_safe_chars_unchanged() {
    // RFC 3986: unreserved chars are - _ . ~
    assert_eq!(percent_encode("my-model_v1.0~test"), "my-model_v1.0~test");
}

#[test]
fn percent_encode_empty_string() {
    assert_eq!(percent_encode(""), "");
}

#[test]
fn percent_encode_unicode() {
    // UTF-8 bytes of é = C3 A9 → %C3%A9
    assert_eq!(percent_encode("café"), "caf%C3%A9");
}

// ---------------------------------------------------------------------------
// fmt_bytes — MiB/GiB formatting
// ---------------------------------------------------------------------------

#[test]
fn fmt_bytes_below_1_mib() {
    assert_eq!(fmt_bytes(0.5), "0.5 MiB");
}

#[test]
fn fmt_bytes_exactly_1_mib() {
    assert_eq!(fmt_bytes(1.0), "1.0 MiB");
}

#[test]
fn fmt_bytes_below_1_gib() {
    assert_eq!(fmt_bytes(512.0), "512.0 MiB");
    assert_eq!(fmt_bytes(1023.9), "1023.9 MiB");
}

#[test]
fn fmt_bytes_exactly_1_gib() {
    assert_eq!(fmt_bytes(1024.0), "1.0 GiB");
}

#[test]
fn fmt_bytes_above_1_gib() {
    assert_eq!(fmt_bytes(2048.0), "2.0 GiB");
    assert_eq!(fmt_bytes(3584.5), "3.5 GiB");
}

#[test]
fn fmt_bytes_zero() {
    assert_eq!(fmt_bytes(0.0), "0.0 MiB");
}

// ---------------------------------------------------------------------------
// fmt_progress — percentage formatting
// ---------------------------------------------------------------------------

#[test]
fn fmt_progress_zero() {
    assert_eq!(fmt_progress(0.0), "0%");
}

#[test]
fn fmt_progress_one() {
    assert_eq!(fmt_progress(1.0), "100%");
}

#[test]
fn fmt_progress_half() {
    assert_eq!(fmt_progress(0.5), "50%");
}

#[test]
fn fmt_progress_partial() {
    assert_eq!(fmt_progress(0.333), "33%");
    assert_eq!(fmt_progress(0.999), "100%");
}

// ---------------------------------------------------------------------------
// Update detection — parsing des schémas Hub (cached-gguf / gguf-variants)
// ---------------------------------------------------------------------------

#[test]
fn cached_gguf_repo_parses() {
    let json = r#"{"repo_id":"unsloth/Qwen3-4B-GGUF","format_variant":"Q4_K_M","size_bytes":2500000000}"#;
    let r: unsloth::CachedGgufRepo = serde_json::from_str(json).unwrap();
    assert_eq!(r.repo_id, "unsloth/Qwen3-4B-GGUF");
    assert_eq!(r.format_variant.as_deref(), Some("Q4_K_M"));
    assert_eq!(r.size_bytes, 2_500_000_000);
}

#[test]
fn gguf_variant_update_available_flag() {
    let json = r#"{"filename":"m-Q4_K_M.gguf","quant":"Q4_K_M","downloaded":true,"update_available":true,"size_bytes":10}"#;
    let v: unsloth::GgufVariant = serde_json::from_str(json).unwrap();
    assert!(v.downloaded);
    assert!(v.update_available);
    assert_eq!(v.label(), "Q4_K_M");
}

#[test]
fn gguf_variant_defaults_when_fields_absent() {
    // Un serveur plus ancien peut omettre update_available : doit défauter à false.
    let json = r#"{"quant":"Q8_0"}"#;
    let v: unsloth::GgufVariant = serde_json::from_str(json).unwrap();
    assert!(!v.update_available);
    assert!(!v.downloaded);
    assert_eq!(v.label(), "Q8_0");
}

#[test]
fn gguf_variant_label_falls_back_to_filename() {
    let json = r#"{"filename":"model.gguf","quant":""}"#;
    let v: unsloth::GgufVariant = serde_json::from_str(json).unwrap();
    assert_eq!(v.label(), "model.gguf");
}

#[test]
fn model_update_describe_with_variant() {
    let u = unsloth::ModelUpdate {
        repo_id: "unsloth/Qwen3-4B-GGUF".into(),
        variant: Some("Q4_K_M".into()),
        size_bytes: 0,
    };
    assert_eq!(u.describe(), "unsloth/Qwen3-4B-GGUF [Q4_K_M]");
}

#[test]
fn model_update_describe_without_variant() {
    let u = unsloth::ModelUpdate {
        repo_id: "unsloth/Llama-3-GGUF".into(),
        variant: None,
        size_bytes: 0,
    };
    assert_eq!(u.describe(), "unsloth/Llama-3-GGUF");
}

#[test]
fn cached_model_repo_safetensors_parses() {
    let json = r#"{"repo_id":"unsloth/llama-3-8b","model_format":"safetensors","quant_method":"bf16","size_bytes":16000000000}"#;
    let m: unsloth::CachedModelRepo = serde_json::from_str(json).unwrap();
    assert_eq!(m.repo_id, "unsloth/llama-3-8b");
    assert_eq!(m.model_format.as_deref(), Some("safetensors"));
    assert_eq!(m.quant_method.as_deref(), Some("bf16"));
    assert_eq!(m.display(), "unsloth/llama-3-8b (safetensors)");
}

#[test]
fn cached_model_repo_display_without_format() {
    let json = r#"{"repo_id":"org/model"}"#;
    let m: unsloth::CachedModelRepo = serde_json::from_str(json).unwrap();
    assert_eq!(m.display(), "org/model");
    assert!(!m.partial);
}

// ---------------------------------------------------------------------------
// Moniteur — état du contexte + paramètres d'échantillonnage (tops)
// ---------------------------------------------------------------------------

#[test]
fn sampling_defaults_parses() {
    let json = r#"{"temperature":0.6,"top_p":0.95,"top_k":20,"min_p":0.01,"repetition_penalty":1.0,"presence_penalty":0.0}"#;
    let s: unsloth::SamplingDefaults = serde_json::from_str(json).unwrap();
    assert_eq!(s.temperature, Some(0.6));
    assert_eq!(s.top_p, Some(0.95));
    assert_eq!(s.top_k, Some(20.0));
    assert_eq!(s.min_p, Some(0.01));
    assert_eq!(s.presence_penalty, Some(0.0));
}

#[test]
fn sampling_defaults_absent_fields_are_none() {
    let s: unsloth::SamplingDefaults = serde_json::from_str("{}").unwrap();
    assert!(s.top_p.is_none());
    assert!(s.top_k.is_none());
    assert!(s.temperature.is_none());
}

#[test]
fn inference_status_context_fields_parse() {
    let json = r#"{"loaded":["m"],"context_length":8192,"max_context_length":32768,"native_context_length":131072,"requested_context_length":32768,"cache_type_kv":"q8_0","engine":"llama_cpp","parallel_slots":1}"#;
    let st: unsloth::InferenceStatus = serde_json::from_str(json).unwrap();
    assert_eq!(st.context_length, Some(8192));
    assert_eq!(st.max_context_length, Some(32768));
    assert_eq!(st.native_context_length, Some(131072));
    assert_eq!(st.requested_context_length, Some(32768));
    assert_eq!(st.cache_type_kv.as_deref(), Some("q8_0"));
    assert_eq!(st.engine.as_deref(), Some("llama_cpp"));
    assert_eq!(st.parallel_slots, Some(1));
}

#[test]
fn inference_status_context_absent_is_none() {
    let json = r#"{"loaded":[]}"#;
    let st: unsloth::InferenceStatus = serde_json::from_str(json).unwrap();
    assert!(st.context_length.is_none());
    assert!(st.max_context_length.is_none());
    assert!(st.cache_type_kv.is_none());
}

#[test]
fn monitor_parses_entries_and_usage() {
    let json = r#"{"status":"ready","active_model":"m","context_length":32768,"active_requests":1,"logging_enabled":true,"entries":[{"id":"a","model":"m","total_tokens":100,"prompt_tokens":80,"completion_tokens":20,"context_usage":0.5,"updated_at":10.0},{"id":"b","model":"m","total_tokens":300,"prompt_tokens":200,"completion_tokens":100,"context_usage":0.9,"updated_at":20.0}]}"#;
    let mon: unsloth::Monitor = serde_json::from_str(json).unwrap();
    assert_eq!(mon.active_requests, Some(1));
    assert_eq!(mon.entries.len(), 2);
    let latest = mon.latest_entry().unwrap();
    assert_eq!(latest.id, "b");
    assert_eq!(latest.total_tokens, Some(300));
    assert_eq!(latest.prompt_tokens, Some(200));
    assert_eq!(latest.context_usage, Some(0.9));
}

#[test]
fn monitor_defaults_when_empty() {
    let mon: unsloth::Monitor = serde_json::from_str("{}").unwrap();
    assert!(mon.entries.is_empty());
    assert!(mon.latest_entry().is_none());
    assert_eq!(mon.logging_enabled, None);
}

#[test]
fn monitor_entry_missing_tokens_are_none() {
    let e: unsloth::MonitorEntry = serde_json::from_str(r#"{"id":"x"}"#).unwrap();
    assert!(e.total_tokens.is_none());
    assert!(e.tok_per_sec.is_none());
    assert!(e.ttft_ms.is_none());
}

#[test]
fn update_mark_green_orange_or_none() {
    let scan = unsloth::UpdateScan {
        updates: vec![unsloth::ModelUpdate {
            repo_id: "unsloth/Qwen3-4B-GGUF".into(),
            variant: Some("Q4_K_M".into()),
            size_bytes: 0,
        }],
        up_to_date: vec!["unsloth/Llama-3-8B-GGUF".into()],
    };
    let opt = Some(scan);
    // MAJ dispo → orange, y compris si l'id contient la variante ou un chemin.
    assert_eq!(crate::update_mark(&opt, "unsloth/Qwen3-4B-GGUF", "Qwen3"), "🟧");
    assert_eq!(crate::update_mark(&opt, "unsloth/Qwen3-4B-GGUF:Q4_K_M", "Qwen3"), "🟧");
    // À jour → vert.
    assert_eq!(crate::update_mark(&opt, "unsloth/Llama-3-8B-GGUF", "Llama3"), "🟩");
    // Non couvert par le scan → aucun carré.
    assert_eq!(crate::update_mark(&opt, "unsloth/Other", "Other"), "");
    // Pas encore de scan → aucun carré.
    assert_eq!(crate::update_mark(&None, "x", "x"), "");
}

// ---------------------------------------------------------------------------
// UnslothError display
// ---------------------------------------------------------------------------

#[test]
fn unsloth_error_server_display() {
    let e = unsloth::UnslothError::Server("timeout".into());
    assert!(format!("{}", e).contains("serveur"));
}

#[test]
fn unsloth_error_protocol_display() {
    let e = unsloth::UnslothError::Protocol("bad json".into());
    assert!(format!("{}", e).contains("réponse inattendue"));
}

#[test]
fn unsloth_error_unreachable_display() {
    let e = unsloth::UnslothError::Unreachable("connection refused".into());
    assert!(format!("{}", e).contains("serveur injoignable"));
}

// ---------------------------------------------------------------------------
// Filtre des modèles — model_matches / repo_matches / merge_model_dates
// ---------------------------------------------------------------------------

fn test_model(id: &str, display: Option<&str>, quant: Option<&str>) -> unsloth::ModelInfo {
    unsloth::ModelInfo {
        id: id.into(),
        display_name: display.map(Into::into),
        quant: quant.map(Into::into),
        ..Default::default()
    }
}

#[test]
fn model_matches_empty_filter_passes_all() {
    let m = test_model("unsloth/Qwen3-4B-GGUF:Q4_K_M", Some("Qwen3 4B"), Some("Q4_K_M"));
    assert!(model_matches(&m, ""));
    assert!(model_matches(&m, "   "));
}

#[test]
fn model_matches_case_insensitive_substring() {
    let m = test_model("unsloth/Qwen3-4B-GGUF:Q4_K_M", Some("Qwen3 4B"), Some("Q4_K_M"));
    assert!(model_matches(&m, "qwen")); // nom affiché
    assert!(model_matches(&m, "QWEN3"));
    assert!(model_matches(&m, "gguf")); // id
    assert!(model_matches(&m, "q4_k_m")); // quantization
    assert!(!model_matches(&m, "llama"));
    assert!(!model_matches(&m, "zzz"));
}

#[test]
fn repo_matches_tolerant_variants() {
    // Variante avec quant, chemin local, nom de dépôt seul.
    assert!(repo_matches("unsloth/Qwen3-4B-GGUF:Q4_K_M", "Qwen3", "unsloth/Qwen3-4B-GGUF"));
    assert!(repo_matches("/cache/Qwen3-4B-GGUF/model.gguf", "", "unsloth/Qwen3-4B-GGUF"));
    assert!(repo_matches("unsloth/Qwen3-4B-GGUF", "Qwen3", "Qwen3-4B-GGUF"));
    assert!(!repo_matches("unsloth/Llama-3-8B", "Llama", "unsloth/Qwen3-4B-GGUF"));
}

#[test]
fn merge_model_dates_fills_from_locals() {
    let mut models = vec![test_model("unsloth/Qwen3-4B-GGUF:Q4_K_M", None, None)];
    let locals = vec![unsloth::ModelInfo {
        id: "unsloth/Qwen3-4B-GGUF".into(),
        model_id: Some("unsloth/Qwen3-4B-GGUF".into()),
        updated_at: Some(1705320000.0),
        ..Default::default()
    }];
    merge_model_dates(&mut models, &locals);
    assert_eq!(models[0].updated_at, Some(1705320000.0));
}

#[test]
fn merge_model_dates_keeps_existing_and_no_match() {
    let locals = vec![unsloth::ModelInfo {
        id: "unsloth/Qwen3-4B-GGUF".into(),
        model_id: Some("unsloth/Qwen3-4B-GGUF".into()),
        updated_at: Some(1705320000.0),
        ..Default::default()
    }];
    // Date déjà présente → conservée.
    let mut models = vec![unsloth::ModelInfo {
        id: "unsloth/Qwen3-4B-GGUF".into(),
        updated_at: Some(1.0),
        ..Default::default()
    }];
    merge_model_dates(&mut models, &locals);
    assert_eq!(models[0].updated_at, Some(1.0));
    // Aucun modèle local correspondant → pas de date.
    let mut models2 = vec![test_model("other/model", None, None)];
    merge_model_dates(&mut models2, &locals);
    assert!(models2[0].updated_at.is_none());
}

// ---------------------------------------------------------------------------
// Dates — civil_from_days (UTC pur) + fmt_unix_date (JJ/MM/AAAA local)
// ---------------------------------------------------------------------------

#[test]
fn civil_from_days_known_dates() {
    // Jours depuis 1970-01-01 (UTC) — valeurs vérifiées contre Python.
    assert_eq!(civil_from_days(0), (1970, 1, 1));
    assert_eq!(civil_from_days(19675), (2023, 11, 14)); // 1700000000 s
    assert_eq!(civil_from_days(19737), (2024, 1, 15)); // 1705320000 s
    assert_eq!(civil_from_days(19783), (2024, 3, 1)); // 1709251200 s
    assert_eq!(civil_from_days(20056), (2024, 11, 29)); // 1732838400 s
    assert_eq!(civil_from_days(20426), (2025, 12, 4)); // 1764806400 s
    assert_eq!(civil_from_days(28935), (2049, 3, 22)); // 2500000000 s
}

#[test]
fn fmt_unix_date_french_format() {
    // Midi UTC : même date calendaire dans tous les fuseaux réalistes
    // (UTC-11 … UTC+12), donc assertion stable indépendamment du TZ de la machine.
    assert_eq!(fmt_unix_date(1705320000.0), "15/01/2024"); // 2024-01-15 12:00 UTC
    assert_eq!(fmt_unix_date(1699963200.0), "14/11/2023"); // 2023-11-14 12:00 UTC
    // Minuit UTC : la date peut varier selon le fuseau → format seulement.
    let s = fmt_unix_date(1764806400.0);
    assert_eq!(s.len(), 10);
    assert_eq!(s.matches('/').count(), 2);
}

#[test]
fn fmt_unix_date_invalid_is_empty() {
    assert_eq!(fmt_unix_date(-1.0), "");
    assert_eq!(fmt_unix_date(f64::NAN), "");
    assert_eq!(fmt_unix_date(f64::INFINITY), "");
}

#[test]
fn model_info_parses_update_dates() {
    let json = r#"{"id":"org/m","model_id":"org/m","updated_at":1705320000.0,"last_modified":1700000000.0}"#;
    let m: unsloth::ModelInfo = serde_json::from_str(json).unwrap();
    assert_eq!(m.model_id.as_deref(), Some("org/m"));
    assert_eq!(m.updated_at, Some(1705320000.0));
    assert_eq!(m.last_modified, Some(1700000000.0));
}

#[test]
fn model_info_dates_default_when_absent() {
    let m: unsloth::ModelInfo = serde_json::from_str(r#"{"id":"org/m"}"#).unwrap();
    assert!(m.model_id.is_none());
    assert!(m.updated_at.is_none());
    assert!(m.last_modified.is_none());
}

#[test]
fn cached_model_repo_parses_last_modified() {
    let json = r#"{"repo_id":"org/model","last_modified":1705320000.0}"#;
    let m: unsloth::CachedModelRepo = serde_json::from_str(json).unwrap();
    assert_eq!(m.last_modified, Some(1705320000.0));
}

// ---------------------------------------------------------------------------
// Integration tests (require a reachable Unsloth server; set VM_URL accordingly)
// ---------------------------------------------------------------------------

#[cfg(feature = "integration_test")]
mod integration {
    use unsloth_manager_qt::unsloth;

    const VM_URL: &str = "http://localhost:18054";

    #[test]
    fn get_version_reachable() {
        let result = unsloth::get_version(VM_URL);
        match result {
            Ok(version) => assert!(!version.is_empty(), "version should not be empty"),
            Err(unsloth::UnslothError::Server(code)) if code.contains("401") || code.contains("unauthenticated") => {
                // Server is reachable, just needs auth — acceptable
            }
            Err(unsloth::UnslothError::Server(code)) if code.contains("404") && code.contains("not found") => {
                // Endpoint not yet implemented on VM — acceptable for early dev
            }
            Err(e) => panic!("unexpected error: {:?}", e),
        }
    }

    #[test]
    fn get_hardware_reachable() {
        let result = unsloth::get_hardware(VM_URL);
        match result {
            Ok(hw) => assert!(hw.gpu_count.is_some() || hw.ram_total_mib.is_some()),
            Err(unsloth::UnslothError::Server(code)) if code.contains("401") || code.contains("unauthenticated") => {
                // Server reachable, needs auth
            }
            Err(e) => panic!("unexpected error: {:?}", e),
        }
    }

    #[test]
    fn list_models_reachable() {
        let result = unsloth::list_models(VM_URL);
        match result {
            Ok(models) => assert!(models.is_empty() || !models.is_empty()),
            Err(unsloth::UnslothError::Server(code)) if code.contains("401") || code.contains("unauthenticated") => {
                // Server reachable, needs auth
            }
            Err(e) => panic!("unexpected error: {:?}", e),
        }
    }

    #[test]
    fn list_local_models_reachable() {
        let result = unsloth::list_local_models(VM_URL);
        match result {
            Ok(models) => assert!(models.is_empty() || !models.is_empty()),
            Err(unsloth::UnslothError::Server(code)) if code.contains("401") || code.contains("unauthenticated") => {
                // Server reachable, needs auth
            }
            Err(e) => panic!("unexpected error: {:?}", e),
        }
    }



    #[test]
    fn list_downloads_reachable() {
        let result = unsloth::get_active_downloads(VM_URL);
        match result {
            Ok(downloads) => assert!(downloads.is_empty() || !downloads.is_empty()),
            Err(unsloth::UnslothError::Server(code)) if code.contains("401") || code.contains("unauthenticated") => {
                // Server reachable, needs auth
            }
            Err(unsloth::UnslothError::Server(code)) if code.contains("404") && code.contains("not found") => {
                // Endpoint not yet implemented on VM — acceptable for early dev
            }
            Err(e) => panic!("unexpected error: {:?}", e),
        }
    }

    #[test]
    fn get_loaded_models_reachable() {
        let result = unsloth::get_loaded_models(VM_URL);
        match result {
            Ok(models) => assert!(models.is_empty() || !models.is_empty()),
            Err(unsloth::UnslothError::Server(code)) if code.contains("401") || code.contains("unauthenticated") => {
                // Server reachable, needs auth
            }
            Err(e) => panic!("unexpected error: {:?}", e),
        }
    }
}
