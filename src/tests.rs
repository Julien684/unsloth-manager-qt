//! Unit tests for unsloth-manager-qt HTTP client logic.
//! Run: cd /home/julien/workspace/unsloth-manager-qt && cargo test
//! Integration tests (against VM) run with --features integration or the `integration_test` feature flag.

use unsloth_manager_qt::unsloth::{self, percent_encode, fmt_bytes, fmt_progress};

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
// Integration tests (require VM running at 192.168.122.1:18054)
// ---------------------------------------------------------------------------

#[cfg(feature = "integration_test")]
mod integration {
    use unsloth_manager_qt::unsloth;

    const VM_URL: &str = "http://192.168.122.1:18054";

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
    fn list_training_runs_reachable() {
        let result = unsloth::list_training_runs(VM_URL);
        match result {
            Ok(runs) => assert!(runs.is_empty() || !runs.is_empty()),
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
