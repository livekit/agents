//! Job-independent token requests to the signed-in CLI that launched this process.

use std::time::Duration;

use livekit_api::services::{TokenGrants, TokenProviderError};
use livekit_token::{AgentThreadGrants, Claims};
use serde_json::{Value, json};

/// Never serialize or log the capability inherited from lk.
#[derive(Clone, PartialEq, Eq)]
pub struct Broker {
    port: u16,
    secret: String,
    proof: String,
    project: String,
}

impl Broker {
    pub fn from_env(project: &str, key: &str, secret: &str) -> Option<Self> {
        if !crate::token::uses_job_token(key, secret) || project.is_empty() {
            return None;
        }
        let value = crate::env::server_setting("LIVEKIT_DEV_TOKEN_BROKER")?;
        let (port, credentials) = value.split_once(':')?;
        let (secret, proof) = credentials.split_once(':')?;
        if secret.is_empty() || proof.is_empty() {
            return None;
        }
        Some(Self {
            port: port.parse().ok()?,
            secret: secret.into(),
            proof: proof.into(),
            project: project.into(),
        })
    }

    async fn request(&self, mut body: Value) -> Result<String, TokenProviderError> {
        body["project"] = self.project.clone().into();
        let client = crate::tls::build(
            crate::tls::http_client_builder()?
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .timeout(Duration::from_secs(12)),
        )?;
        let response = client
            .post(format!("http://127.0.0.1:{}/v1/token", self.port))
            .bearer_auth(&self.secret)
            .header("Content-Type", "application/json")
            .body(body.to_string())
            .send()
            .await?
            .error_for_status()?;
        // A stale subprocess must not trust a new listener that reused the CLI's port.
        if response.headers().get("X-LiveKit-Broker").and_then(|v| v.to_str().ok())
            != Some(self.proof.as_str())
        {
            return Err("unrecognized lk token broker".into());
        }
        Ok(response.text().await?)
    }

    pub async fn thread(&self, grants: TokenGrants) -> Result<String, TokenProviderError> {
        self.request(json!({"thread":grants.agent_thread})).await
    }

    pub async fn database(&self, id: &str) -> Result<String, TokenProviderError> {
        if id.starts_with("AT_") {
            self.request(json!({"thread":{"threadIds":[id],"sql":true}})).await
        } else {
            self.request(json!({"databaseId":id})).await
        }
    }

    fn destination(&self, endpoint: &str) -> Result<(String, String), TokenProviderError> {
        let destination = url::Url::parse(endpoint)?;
        let mut project = url::Url::parse(&self.project)?;
        let scheme = match project.scheme() {
            "wss" | "https" => "https",
            "ws" | "http" => "http",
            _ => return Err("invalid LiveKit project URL".into()),
        };
        project.set_scheme(scheme).map_err(|_| "invalid project scheme")?;
        if destination.origin() != project.origin()
            || destination.query().is_some()
            || destination.fragment().is_some()
            || !destination.username().is_empty()
            || destination.password().is_some()
        {
            return Err("delegation requires an endpoint on this project".into());
        }
        let mut parts = destination.path().trim_start_matches('/').split('/');
        let (Some("agents"), Some(agent), Some(deployment), Some(path)) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err("invalid agent endpoint".into());
        };
        if agent.is_empty() || deployment.is_empty() || path.is_empty() {
            return Err("invalid agent endpoint".into());
        }
        Ok((agent.into(), deployment.into()))
    }

    pub fn serves(&self, endpoint: &str) -> bool {
        self.destination(endpoint).is_ok()
    }

    pub async fn card(&self, endpoint: &str) -> Result<String, TokenProviderError> {
        let (agent, deployment) = self.destination(endpoint)?;
        self.request(json!({"delegate":{"agent":agent,"deployment":deployment,"card":true}})).await
    }

    pub async fn delegate(
        &self,
        endpoint: &str,
        thread: Option<&str>,
        session: Option<&str>,
    ) -> Result<DelegateGrant, TokenProviderError> {
        let (agent, deployment) = self.destination(endpoint)?;
        let mut grant = AgentThreadGrants { read: true, write: true, ..Default::default() };
        if let Some(id) = thread {
            grant.thread_ids.push(id.into());
        } else {
            // A later turn can resume this session's remote thread. Never derive
            // authority from a context ID returned by the peer.
            grant.scope = session
                .filter(|id| !id.is_empty())
                .map_or_else(|| crate::strings::shortuuid("dev-"), |id| format!("dev-{id}"));
            grant.create = true;
        }
        let token = self
            .request(json!({
                "delegate": {
                    "agent": agent,
                    "deployment": deployment,
                    "threadId": thread.unwrap_or_default(),
                    "scope": grant.scope,
                }
            }))
            .await?;
        // Only accept the exact authority requested from our authenticated launcher.
        let claims = Claims::from_unverified(&token)?;
        if claims.sub != "delegate"
            || claims.agent_thread != grant
            || !claims.agent_endpoint.call
            || claims.agent_endpoint.agent_name != agent
            || claims.agent_endpoint.deployment != deployment
        {
            return Err("lk returned different delegation grants".into());
        }
        Ok(DelegateGrant { token, endpoint: endpoint.into(), claims })
    }
}

/// Constructible only from the launcher's response, never from a host-supplied JWT.
pub struct DelegateGrant {
    pub(crate) token: String,
    pub(crate) endpoint: String,
    pub(crate) claims: Claims,
}

impl DelegateGrant {
    pub fn token(&self) -> &str {
        &self.token
    }
}
