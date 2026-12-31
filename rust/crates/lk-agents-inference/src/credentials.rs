use lk_agents_abi::errors::Invalid;
use lk_agents_abi::errors::{ApiError, ErrorKind};
use lk_agents_abi::inference::GatewayCredentials;

/// `api_key if is_given(api_key) else os.getenv("LIVEKIT_INFERENCE_API_KEY",
/// os.getenv("LIVEKIT_API_KEY", ""))`. A set-but-empty `LIVEKIT_INFERENCE_API_KEY` shadows
/// `LIVEKIT_API_KEY`, and an explicit `Some("")` is taken as given.
pub fn resolve_credential(
    explicit: Option<&str>,
    inference_env: Option<&str>,
    livekit_env: Option<&str>,
) -> String {
    if let Some(value) = explicit {
        return value.to_owned();
    }
    // `.or()`, not `.filter(|v| !v.is_empty()).or()`: presence, not truthiness.
    inference_env.or(livekit_env).unwrap_or("").to_owned()
}

/// `inference` is `LIVEKIT_INFERENCE_API_KEY` and `server` the server's `LIVEKIT_API_KEY`, as the
/// caller read them.
pub fn resolve_api_key(
    explicit: Option<&str>,
    inference: Option<&str>,
    server: Option<&str>,
) -> Result<String, ApiError> {
    let key = resolve_credential(explicit, inference, server);
    if key.is_empty() {
        return Err(ApiError::new(
            ErrorKind::Auth,
            "api_key is required, either as argument or set LIVEKIT_API_KEY environmental variable",
        ));
    }
    Ok(key)
}

/// The same ladder for the secret.
pub fn resolve_api_secret(
    explicit: Option<&str>,
    inference: Option<&str>,
    server: Option<&str>,
) -> Result<String, ApiError> {
    let secret = resolve_credential(explicit, inference, server);
    if secret.is_empty() {
        return Err(ApiError::new(
            ErrorKind::Auth,
            "api_secret is required, either as argument or set LIVEKIT_API_SECRET environmental variable",
        ));
    }
    Ok(secret)
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn server(name: &str) -> Option<String> {
    lk_agents_net::env::server_setting(name)
}

/// The ladders, the gateway URL and the identification headers as the host calls them.
pub struct Credentials;

impl lk_agents_abi::inference::InferenceCredentials for Credentials {
    fn inference_api_key(explicit: Option<String>) -> String {
        let (inference, server) = (env("LIVEKIT_INFERENCE_API_KEY"), server("LIVEKIT_API_KEY"));
        resolve_credential(explicit.as_deref(), inference.as_deref(), server.as_deref())
    }

    fn inference_api_secret(explicit: Option<String>) -> String {
        let inference = env("LIVEKIT_INFERENCE_API_SECRET");
        let server = server("LIVEKIT_API_SECRET");
        resolve_credential(explicit.as_deref(), inference.as_deref(), server.as_deref())
    }

    fn inference_url() -> String {
        let (inference, server) = (env("LIVEKIT_INFERENCE_URL"), server("LIVEKIT_URL"));
        crate::headers::default_inference_url(inference.as_deref(), server.as_deref())
    }

    fn inference_credentials(
        base_url: Option<String>,
        api_key: Option<String>,
        api_secret: Option<String>,
    ) -> Result<GatewayCredentials, Invalid> {
        let invalid = |error: ApiError| Invalid(error.message);
        let inference = env("LIVEKIT_INFERENCE_API_KEY");
        let server_key = server("LIVEKIT_API_KEY");
        let key =
            resolve_credential(api_key.as_deref(), inference.as_deref(), server_key.as_deref());
        let inference = env("LIVEKIT_INFERENCE_API_SECRET");
        let server_secret = server("LIVEKIT_API_SECRET");
        let secret = resolve_credential(
            api_secret.as_deref(),
            inference.as_deref(),
            server_secret.as_deref(),
        );
        // In token mode, a model can be built in process setup, before its job exists, with no
        // key and no secret. Its requests later use the job's inference token.
        if !lk_agents_net::token::uses_job_token(&key, &secret) {
            resolve_api_key(Some(&key), None, None).map_err(invalid)?;
            resolve_api_secret(Some(&secret), None, None).map_err(invalid)?;
        }
        let url = match base_url.filter(|url| !url.is_empty()) {
            Some(url) => url,
            None => Self::inference_url(),
        };
        Ok(GatewayCredentials { base_url: url, api_key: key, api_secret: secret })
    }

    fn use_cloud_detectors(api_key: Option<String>, api_secret: Option<String>) -> bool {
        let key = api_key.or_else(|| env("LIVEKIT_INFERENCE_API_KEY"));
        let secret = api_secret.or_else(|| env("LIVEKIT_INFERENCE_API_SECRET"));
        if key.as_ref().is_some_and(|k| !k.is_empty())
            && secret.as_ref().is_some_and(|s| !s.is_empty())
        {
            return true;
        }

        // Only a Cloud room can supply missing inference credentials for automatic selection.
        let key = key.or_else(|| server("LIVEKIT_API_KEY")).unwrap_or_default();
        let secret = secret.or_else(|| server("LIVEKIT_API_SECRET")).unwrap_or_default();
        lk_agents_net::token::uses_job_token(&key, &secret)
            || lk_agents_net::strings::is_cloud_url(&server("LIVEKIT_URL").unwrap_or_default())
                && !key.is_empty()
                && !secret.is_empty()
    }

    fn identify_host(user_agent: String) {
        lk_agents_net::job_identity::set_user_agent(user_agent);
    }

    fn decision_gateway_url(region: Option<String>) -> Result<String, Invalid> {
        let url = Self::inference_url();
        let Some(region) = region else { return Ok(url) };
        if env("LIVEKIT_INFERENCE_URL").is_some_and(|v| !v.is_empty()) {
            let prefix = format!("{region}.agent-gateway.");
            if !url::Url::parse(&url)
                .ok()
                .is_some_and(|u| u.host_str().is_some_and(|host| host.starts_with(&prefix)))
            {
                log::warn!(target: lk_agents_abi::LOG_TARGET, region_restriction = region.as_str();
                    "LIVEKIT_INFERENCE_URL overrides the {region} gateway. Requests fail if this gateway has no endpoint in {region}. Pass the regional gateway as base_url to use it.");
            }
            return Ok(url);
        }
        if region == "eu" && url == crate::headers::STAGING_INFERENCE_URL {
            return Err(Invalid("no staging inference gateway in region 'eu'".into()));
        }
        Ok(url.replacen("https://", &format!("https://{region}."), 1))
    }

    fn decision_gateway_headers(
        cx: lk_agents_abi::telemetry::Cx,
        api_key: String,
        api_secret: String,
        region: Option<String>,
    ) -> Result<crate::headers::Headers, ApiError> {
        let bearer = lk_agents_net::token::inference_bearer(cx.job(), &api_key, &api_secret)?;
        let mut headers = crate::headers::job_headers(&cx, None);
        headers.insert("Authorization", format!("Bearer {bearer}"));
        headers.insert("Content-Type", "application/json");
        if let Some(region) = region {
            headers.insert("X-LiveKit-Deployment-Tags", region);
        }
        Ok(headers)
    }

    fn inference_identity_headers(
        cx: lk_agents_abi::telemetry::Cx,
        inference_class: Option<String>,
    ) -> crate::headers::Headers {
        crate::headers::job_headers(&cx, inference_class.as_deref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Catches: `inference.filter(non_empty).or(livekit)` (an empty inference key must shadow), or
    // an explicit empty string treated as "not given".
    #[test]
    fn explicit_then_inference_then_general_and_empty_counts_as_set() {
        for (explicit, inference, general, want) in [
            (None, Some(""), Some("general"), ""),
            (None, None, Some("general"), "general"),
            (None, Some("specific"), Some("general"), "specific"),
            (None, None, None, ""),
            (Some(""), Some("specific"), Some("general"), ""),
            (Some("mine"), Some("specific"), None, "mine"),
        ] {
            assert_eq!(resolve_credential(explicit, inference, general), want);
        }
    }
}
