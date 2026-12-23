//! Job-independent token requests to the signed-in CLI that launched this process.

use lk_agents_abi::delegation::remote::ControlTarget;
use std::time::{Duration, SystemTime};

use livekit_api::services::{TokenGrants, TokenProviderError};
use livekit_token::{AgentThreadGrants, Claims};
use serde_json::{Value, json};

/// No storage request was dispatched if the launcher could not supply a token.
pub fn transient(error: &TokenProviderError) -> bool {
    error.downcast_ref::<reqwest::Error>().is_some_and(|e| {
        e.is_connect()
            || e.is_timeout()
            || e.is_body()
            || e.status().is_some_and(|status| {
                status.is_server_error() || matches!(status.as_u16(), 408 | 429)
            })
    })
}

pub fn refused(error: &TokenProviderError) -> bool {
    error
        .downcast_ref::<reqwest::Error>()
        .and_then(|e| e.status())
        .is_some_and(|s| matches!(s.as_u16(), 401 | 403))
}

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

    pub async fn inference(&self) -> Result<String, TokenProviderError> {
        self.request(json!({"inference":true})).await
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
        if !project.username().is_empty()
            || project.password().is_some()
            || destination.origin() != project.origin()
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
        let decode = |segment: &str| -> Result<String, TokenProviderError> {
            Ok(percent_encoding::percent_decode_str(segment).decode_utf8()?.into_owned())
        };
        Ok((decode(agent)?, decode(deployment)?))
    }

    pub fn serves(&self, endpoint: &str) -> bool {
        self.destination(endpoint).is_ok()
    }

    // Only token issuance is safe to repeat here. Storage owns its own retry budget.
    async fn delegation_token(&self, body: Value) -> Result<String, TokenProviderError> {
        match self.request(body.clone()).await {
            Err(error) if transient(&error) => self.request(body).await,
            result => result,
        }
    }

    pub async fn card(&self, endpoint: &str) -> Result<String, TokenProviderError> {
        let (agent, deployment) = self.destination(endpoint)?;
        self.delegation_token(
            json!({"delegate":{"agent":agent,"deployment":deployment,"card":true}}),
        )
        .await
    }

    pub async fn delegate(
        &self,
        endpoint: &str,
        target: ControlTarget,
    ) -> Result<DelegateGrant, TokenProviderError> {
        let (agent, deployment) = self.destination(endpoint)?;
        let mut grant = AgentThreadGrants { read: true, write: true, ..Default::default() };
        match &target {
            ControlTarget::ThreadId(id) => grant.thread_ids.push(id.clone()),
            ControlTarget::DevScope(scope) => {
                grant.scope = scope.clone();
                grant.create = true;
            }
        }
        let token = self
            .delegation_token(json!({
                "delegate": {
                    "agent": agent,
                    "deployment": deployment,
                    "threadId": grant.thread_ids.first().map_or("", String::as_str),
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
            || claims.agent_endpoint.deployment != if deployment == "_" { "" } else { &deployment }
        {
            return Err("lk returned different delegation grants".into());
        }
        Ok(DelegateGrant { token, endpoint: endpoint.into(), claims, broker: self.clone(), target })
    }
}

/// Constructible only from the launcher's response, never from a host-supplied JWT.
pub struct DelegateGrant {
    broker: Broker,
    target: ControlTarget,
    pub(crate) token: String,
    pub(crate) endpoint: String,
    pub(crate) claims: Claims,
}

impl DelegateGrant {
    pub fn target(&self) -> &ControlTarget {
        &self.target
    }

    /// The CLI caches by grant and refreshes within 30 seconds of expiry.
    pub(crate) async fn renewal(&self) -> Result<Option<Self>, TokenProviderError> {
        let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH)?.as_secs();
        if u64::try_from(self.claims.exp).is_ok_and(|exp| exp > now + 30) {
            return Ok(None);
        }
        self.broker.delegate(&self.endpoint, self.target.clone()).await.map(Some)
    }

    pub fn token(&self) -> &str {
        &self.token
    }
}
