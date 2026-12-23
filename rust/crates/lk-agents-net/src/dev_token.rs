//! RTC jobs use CreateJobToken. Jobless requests use the signed-in CLI.
use crate::job_token;
use lk_agents_abi::errors::{ApiError, ErrorKind};
use lk_agents_abi::telemetry::record::JobKey;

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
    error.downcast_ref::<ApiError>().is_some_and(|e| e.error_kind == ErrorKind::Auth)
        || error
            .downcast_ref::<reqwest::Error>()
            .and_then(|e| e.status())
            .is_some_and(|s| matches!(s.as_u16(), 401 | 403))
}

/// Never serialize or log the capability inherited from lk.
#[derive(Clone, PartialEq, Eq)]
pub struct Broker {
    source: Source,
    project: String,
}

#[derive(Clone, PartialEq, Eq)]
enum Source {
    Cli { port: u16, secret: String, proof: String },
    Job(JobKey),
}

impl Broker {
    pub fn for_job(project: &str, key: &str, secret: &str, job: Option<&JobKey>) -> Option<Self> {
        if let Some(job) = job
            && crate::token::uses_job_token(key, secret)
            && !project.is_empty()
            && !crate::job_identity::of(Some(job)).is_some_and(|identity| identity.fake)
        {
            return Some(Self { project: project.into(), source: Source::Job(job.clone()) });
        }
        Self::from_env(project, key, secret)
    }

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
            source: Source::Cli {
                port: port.parse().ok()?,
                secret: secret.into(),
                proof: proof.into(),
            },
            project: project.into(),
        })
    }

    async fn request(&self, mut body: Value) -> Result<String, TokenProviderError> {
        let Source::Cli { port, secret, proof } = &self.source else {
            return Err("job tokens must come from the worker".into());
        };
        // A storage handle constructed before dispatch can outlive the launcher credential.
        if Self::from_env(&self.project, "", "").as_ref() != Some(self) {
            return Err(
                ApiError::new(ErrorKind::Auth, "lk token broker no longer available").into()
            );
        }
        body["project"] = self.project.clone().into();
        let client = crate::tls::build(
            crate::tls::http_client_builder()?
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .timeout(Duration::from_secs(12)),
        )?;
        let response = client
            .post(format!("http://127.0.0.1:{port}/v1/token"))
            .bearer_auth(secret)
            .header("Content-Type", "application/json")
            .body(body.to_string())
            .send()
            .await?
            .error_for_status()?;
        // A stale subprocess must not trust a new listener that reused the CLI's port.
        if response.headers().get("X-LiveKit-Broker").and_then(|v| v.to_str().ok())
            != Some(proof.as_str())
        {
            return Err("unrecognized lk token broker".into());
        }
        Ok(response.text().await?)
    }

    pub async fn inference(&self) -> Result<String, TokenProviderError> {
        self.request(json!({"inference":true})).await
    }

    pub async fn thread(&self, grants: TokenGrants) -> Result<String, TokenProviderError> {
        if let Source::Job(job) = &self.source {
            check_thread(job, &grants.agent_thread)?;
            return Ok(job_token::token(
                job,
                &json!({"agentThread":grants.agent_thread}).to_string(),
            )
            .await?);
        }
        self.request(json!({"thread":grants.agent_thread})).await
    }

    pub async fn database(&self, id: &str) -> Result<String, TokenProviderError> {
        if matches!(self.source, Source::Job(_)) {
            return self
                .thread(TokenGrants {
                    agent_thread: AgentThreadGrants {
                        thread_ids: vec![id.to_owned()],
                        sql: true,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .await;
        }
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
        if let Source::Job(job) = &self.source {
            return job_delegate(job, &agent, &deployment, None).await;
        }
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
                grant.scope = match &self.source {
                    Source::Job(job) => job_token::delegate_scope(job, scope)?,
                    Source::Cli { .. } => scope.clone(),
                };
                grant.create = true;
            }
        }
        let token = if let Source::Job(job) = &self.source {
            job_delegate(job, &agent, &deployment, Some(&grant)).await?
        } else {
            self.delegation_token(json!({
                "delegate": {
                    "agent": agent,
                    "deployment": deployment,
                    "threadId": grant.thread_ids.first().map_or("", String::as_str),
                    "scope": grant.scope,
                }
            }))
            .await?
        };
        // Only accept the exact authority requested from the worker or launcher.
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

fn check_thread(job: &JobKey, grant: &AgentThreadGrants) -> Result<(), ApiError> {
    if let Some(id) = job_token::assigned_thread(job)?
        && grant
            == &(AgentThreadGrants {
                thread_ids: vec![id],
                read: grant.read,
                write: grant.write,
                sql: grant.sql,
                ..Default::default()
            })
    {
        return Ok(());
    }
    Err(ApiError::new(ErrorKind::Auth, "RTC jobs can only access their assigned thread"))
}

async fn job_delegate(
    job: &JobKey,
    agent: &str,
    deployment: &str,
    grant: Option<&AgentThreadGrants>,
) -> Result<String, TokenProviderError> {
    let deployment = if deployment == "_" { "" } else { deployment };
    let mut claims = json!({
        "identity": "delegate",
        "agentEndpoint": {"call": true, "agentName": agent, "deployment": deployment}
    });
    if let Some(grant) = grant {
        if !grant.create {
            check_thread(job, grant)?;
        }
        claims["agentThread"] = json!(grant);
    }
    Ok(job_token::token(job, &claims.to_string()).await?)
}

/// Constructible only from a worker or launcher response, never from a host-supplied JWT.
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

    /// Refresh through the original token source before expiry.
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

#[cfg(test)]
#[path = "dev_token_tests.rs"]
mod tests;
