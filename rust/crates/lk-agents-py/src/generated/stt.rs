//! GENERATED FILE -- DO NOT EDIT.
//!
//! Written by `cargo run -p lk-agents-codegen -- --write` (in `rust/`) from the
//! `#[host(class)]` and declared `#[host(proxy)]` traits of `lk-agents-abi`.
//!
//! The `stt` classes.

#![allow(clippy::too_many_arguments, reason = "a host signature takes the parameters it declares")]

use pyo3::prelude::*;

// Declared in rust/crates/lk-agents-abi/src/stt/events.rs.
type SpeechNormalizerImpl =
    <crate::generated::implementations::Selected as super::Implementations>::SpeechNormalizer;

fn _extract_speech_normalizer_started_speech_start_time(
    obj: &Bound<'_, PyAny>,
) -> PyResult<SpeechNormalizerStartedSpeechStartTimeInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<f64>(obj.as_any(), "speech_start_time")).map(Some)
    }
}
type SpeechNormalizerStartedSpeechStartTimeInput = ::std::option::Option<f64>;

/// Normalizes one recognition stream's provider observations into speech events.
/// Owns both START_OF_SPEECH and END_OF_SPEECH: missing boundaries are synthesized, provider
/// boundaries are deduplicated, and a connection boundary settles pending words and open speech.
/// Utterances identify provider speech across transcript revisions, not conversational turns.
/// Turn completion, interruption policy and provider I/O belong to their enclosing owners.
#[pyclass(name = "SpeechNormalizer", module = "livekit.agents._core")]
pub struct SpeechNormalizer(pub(crate) SpeechNormalizerImpl);

#[pymethods]
impl SpeechNormalizer {
    /// `provider_vad`: the provider detects speech itself, so its reported end closes the
    /// speech and a final transcript does not. `transcribes_after_speech_ends`: the
    /// `STTCapabilities` of that name.
    #[new]
    #[pyo3(signature = (provider_vad, transcribes_after_speech_ends))]
    fn new(
        py: Python<'_>,
        provider_vad: bool,
        transcribes_after_speech_ends: bool,
    ) -> PyResult<SpeechNormalizer> {
        let out = crate::py_calls::detached(py, || {
            <SpeechNormalizerImpl as ::lk_agents_abi::stt::events::SpeechNormalizer>::new(
                provider_vad,
                transcribes_after_speech_ends,
            )
        });
        ::pyo3::PyResult::Ok(SpeechNormalizer(out))
    }

    /// Whether a speech is open.
    #[getter]
    fn speaking(&self) -> PyResult<bool> {
        let out =
            <SpeechNormalizerImpl as ::lk_agents_abi::stt::events::SpeechNormalizer>::speaking(
                &self.0,
            );
        ::pyo3::PyResult::Ok(out)
    }

    /// No speech is open and no interim awaits its final: nothing heard is left to transcribe.
    #[getter]
    fn settled(&self) -> PyResult<bool> {
        let out = <SpeechNormalizerImpl as ::lk_agents_abi::stt::events::SpeechNormalizer>::settled(
            &self.0,
        );
        ::pyo3::PyResult::Ok(out)
    }

    /// The events a transcript produces.
    #[pyo3(signature = (transcript))]
    fn transcript<'py>(
        &mut self,
        py: Python<'py>,
        transcript: Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let transcript = crate::generated::records::stt::transcript_from_py(transcript.as_any())?;
        let out =
            <SpeechNormalizerImpl as ::lk_agents_abi::stt::events::SpeechNormalizer>::transcript(
                &mut self.0,
                transcript,
            );
        ::pyo3::PyResult::Ok(
            ::pyo3::types::PyList::new(
                py,
                out.into_iter()
                    .map(|x| crate::generated::records::stt::speech_event_to_py(py, x))
                    .collect::<PyResult<Vec<_>>>()?,
            )?
            .into_any(),
        )
    }

    /// The provider heard speech start, at `speech_start_time` (wall clock) when it says.
    #[pyo3(signature = (speech_start_time = None))]
    fn started<'py>(
        &mut self,
        py: Python<'py>,
        #[pyo3(from_py_with = _extract_speech_normalizer_started_speech_start_time)]
        speech_start_time: SpeechNormalizerStartedSpeechStartTimeInput,
    ) -> PyResult<Bound<'py, PyAny>> {
        let out = <SpeechNormalizerImpl as ::lk_agents_abi::stt::events::SpeechNormalizer>::started(
            &mut self.0,
            speech_start_time,
        );
        ::pyo3::PyResult::Ok(
            ::pyo3::types::PyList::new(
                py,
                out.into_iter()
                    .map(|x| crate::generated::records::stt::speech_event_to_py(py, x))
                    .collect::<PyResult<Vec<_>>>()?,
            )?
            .into_any(),
        )
    }

    /// The provider heard speech end: while words are still owed (an interim's final, or the
    /// words of a provider that transcribes after the speech ends), the speech stays open until
    /// a final, a new speech or the connection's end.
    fn ended<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let out = <SpeechNormalizerImpl as ::lk_agents_abi::stt::events::SpeechNormalizer>::ended(
            &mut self.0,
        );
        ::pyo3::PyResult::Ok(
            ::pyo3::types::PyList::new(
                py,
                out.into_iter()
                    .map(|x| crate::generated::records::stt::speech_event_to_py(py, x))
                    .collect::<PyResult<Vec<_>>>()?,
            )?
            .into_any(),
        )
    }

    /// A connection ended: its pending interim becomes final and the open speech ends, before
    /// the next connection's events.
    fn boundary<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let out =
            <SpeechNormalizerImpl as ::lk_agents_abi::stt::events::SpeechNormalizer>::boundary(
                &mut self.0,
            );
        ::pyo3::PyResult::Ok(
            ::pyo3::types::PyList::new(
                py,
                out.into_iter()
                    .map(|x| crate::generated::records::stt::speech_event_to_py(py, x))
                    .collect::<PyResult<Vec<_>>>()?,
            )?
            .into_any(),
        )
    }
}

// Declared in rust/crates/lk-agents-abi/src/stt/fallback.rs.
type FallbackSttImpl =
    <crate::generated::implementations::Selected as super::Implementations>::FallbackStt;

fn _extract_fallback_stt_new_attempt_timeout(
    obj: &Bound<'_, PyAny>,
) -> PyResult<FallbackSttNewAttemptTimeoutInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "attempt_timeout")
}
type FallbackSttNewAttemptTimeoutInput = f64;

fn _extract_fallback_stt_new_max_retry_per_stt(
    obj: &Bound<'_, PyAny>,
) -> PyResult<FallbackSttNewMaxRetryPerSttInput> {
    crate::py_values::number_from_py::<u32>(obj.as_any(), "max_retry_per_stt")
}
type FallbackSttNewMaxRetryPerSttInput = u32;

fn _extract_fallback_stt_new_retry_interval(
    obj: &Bound<'_, PyAny>,
) -> PyResult<FallbackSttNewRetryIntervalInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "retry_interval")
}
type FallbackSttNewRetryIntervalInput = f64;

fn _extract_fallback_stt_stream_start_time_offset(
    obj: &Bound<'_, PyAny>,
) -> PyResult<FallbackSttStreamStartTimeOffsetInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<f64>(obj.as_any(), "start_time_offset")).map(Some)
    }
}
type FallbackSttStreamStartTimeOffsetInput = ::std::option::Option<f64>;

/// `stt.FallbackAdapter`'s engine as the host builds it; the public class stays Python.
#[pyclass(frozen, weakref, subclass, name = "FallbackStt", module = "livekit.agents._core")]
pub struct FallbackStt(pub(crate) ::std::sync::OnceLock<::std::sync::Arc<FallbackSttImpl>>);

#[pymethods]
impl FallbackStt {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(
        _args: &Bound<'_, ::pyo3::types::PyTuple>,
        _kwargs: Option<&Bound<'_, ::pyo3::types::PyDict>>,
    ) -> Self {
        Self(::std::sync::OnceLock::new())
    }

    /// `stt` in order; a recognize-only one streams over `vad` (`stt.StreamAdapter`).
    /// `observer` hears the chain's availability and failures.
    #[pyo3(signature = (stt, *, vad = None, attempt_timeout = 10.0, max_retry_per_stt = 1, retry_interval = 5.0))]
    fn __init__(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        stt: Bound<'_, PyAny>,
        vad: Option<Bound<'_, PyAny>>,
        #[pyo3(from_py_with = _extract_fallback_stt_new_attempt_timeout)]
        attempt_timeout: FallbackSttNewAttemptTimeoutInput,
        #[pyo3(from_py_with = _extract_fallback_stt_new_max_retry_per_stt)]
        max_retry_per_stt: FallbackSttNewMaxRetryPerSttInput,
        #[pyo3(from_py_with = _extract_fallback_stt_new_retry_interval)]
        retry_interval: FallbackSttNewRetryIntervalInput,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let once = || ::pyo3::exceptions::PyRuntimeError::new_err("FallbackStt.__init__ runs once");
        if slf.get().0.get().is_some() {
            return Err(once());
        }
        let env = crate::process::env();
        let label = crate::py_objects::class_label(slf.as_any())?;
        let observer = crate::generated::llm::ChainObserverProxy::weak(slf.as_any())?;
        let stt = stt.try_iter().and_then(|items| {
            items
                .map(|item| {
                    let item = item?;
                    crate::generated::stt::SttProxy::from_host(item.as_any())
                })
                .collect::<PyResult<Vec<_>>>()
        })?;
        let vad =
            vad.map(|v| crate::generated::vad::VadProxy::from_host(v.as_any())).transpose()?;
        let out = crate::py_calls::detached(py, || {
            <FallbackSttImpl as ::lk_agents_abi::stt::fallback::FallbackStt>::new(
                &env,
                label,
                observer,
                stt,
                vad,
                attempt_timeout,
                max_retry_per_stt,
                retry_interval,
            )
        })
        .map_err(|e: ::lk_agents_abi::errors::Invalid| {
            <::lk_agents_abi::errors::Invalid as crate::py_errors::HostException>::to_py_err(&e)
        })?;
        slf.get().0.set(::std::sync::Arc::new(out)).map_err(|_| once())
    }

    /// Which entry most recently served, as a position in the host's list.
    #[getter]
    #[pyo3(name = "_core_active_index")]
    fn active_index(&self, py: Python<'_>) -> PyResult<usize> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <FallbackSttImpl as ::lk_agents_abi::stt::fallback::FallbackStt>::active_index(engine)
        });
        ::pyo3::PyResult::Ok(out)
    }

    /// The merged capabilities, not the primary's: a caller must not wait for interim results a
    /// secondary never sends.
    #[getter]
    fn capabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <FallbackSttImpl as ::lk_agents_abi::stt::fallback::FallbackStt>::capabilities(engine)
        });
        crate::generated::records::stt::stt_capabilities_to_py(py, out)
    }

    /// Every recovery probe in flight closes its stream, awaited (bounded).
    fn aclose<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let this = ::std::sync::Arc::clone(engine);
        crate::py_calls::future_into_py(py, async move {
            let () =
                <FallbackSttImpl as ::lk_agents_abi::stt::fallback::FallbackStt>::aclose(&this)
                    .await;
            Python::attach(|py| ::pyo3::IntoPyObjectExt::into_py_any((), py))
        })
    }

    /// `_recognize_impl`: the batch path, over whichever entry answers.
    #[pyo3(name = "_core_native_recognize")]
    #[pyo3(signature = (frames, language = None, conn_options = None))]
    fn recognize<'py>(
        &self,
        py: Python<'py>,
        frames: Bound<'_, PyAny>,
        language: Option<Bound<'_, PyAny>>,
        conn_options: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let cx = crate::py_calls::entry_cx()?;
        let frames = frames.try_iter().and_then(|items| {
            items
                .map(|item| {
                    let item = item?;
                    crate::generated::records::rtc_frames::audio_frame_from_py(item.as_any())
                })
                .collect::<PyResult<Vec<_>>>()
        })?;
        let language = language.map(|v| crate::py_values::str_from_py(v.as_any())).transpose()?;
        let conn_options = conn_options
            .map(|v| crate::generated::records::connect::api_connect_options_from_py(v.as_any()))
            .transpose()?;
        let this = ::std::sync::Arc::clone(engine);
        crate::py_calls::future_into_py(py, async move {
            let out = <FallbackSttImpl as ::lk_agents_abi::stt::fallback::FallbackStt>::recognize(&this, cx, frames, language, conn_options)
                .await.map_err(|e: ::lk_agents_abi::errors::ProviderError| <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(&e))?;
            Python::attach(|py| {
                ::pyo3::IntoPyObjectExt::into_py_any(
                    crate::generated::records::stt::speech_event_to_py(py, out)?,
                    py,
                )
            })
        })
    }

    /// Audio in, tee'd to the serving stream and every recovery probe; events out.
    #[pyo3(name = "_core_native_stream")]
    #[pyo3(signature = (*, language = None, start_time_offset = None, conn_options = None))]
    fn stream<'py>(
        &self,
        py: Python<'py>,
        language: Option<Bound<'_, PyAny>>,
        #[pyo3(from_py_with = _extract_fallback_stt_stream_start_time_offset)]
        start_time_offset: FallbackSttStreamStartTimeOffsetInput,
        conn_options: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let cx = crate::py_calls::entry_cx()?;
        let language = language.map(|v| crate::py_values::str_from_py(v.as_any())).transpose()?;
        let conn_options = conn_options
            .map(|v| crate::generated::records::connect::api_connect_options_from_py(v.as_any()))
            .transpose()?;
        let this = ::std::sync::Arc::clone(engine);
        crate::py_calls::future_into_py(py, async move {
            let out = <FallbackSttImpl as ::lk_agents_abi::stt::fallback::FallbackStt>::stream(&this, cx, language, start_time_offset, conn_options)
                .await.map_err(|e: ::lk_agents_abi::errors::ProviderError| <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(&e))?;
            Python::attach(|py| {
                ::pyo3::IntoPyObjectExt::into_py_any(
                    {
                        let (sink, source) = out.split();
                        FallbackRecognizeStream(
                            ::std::boxed::Box::new(sink),
                            ::lk_agents_runtime::net::source::SharedStream::new(
                                ::std::boxed::Box::new(source),
                                ::lk_agents_runtime::process::host_clock(),
                            ),
                        )
                    },
                    py,
                )
            })
        })
    }
}

impl FallbackStt {
    /// The implementation its `__init__` built.
    pub(crate) fn engine(&self) -> PyResult<&::std::sync::Arc<FallbackSttImpl>> {
        self.0.get().ok_or_else(|| crate::py_objects::unbuilt("FallbackStt"))
    }
}

// Wherever the host passes a `::lk_agents_abi::Stt`, an instance of this class is itself once built.
inventory::submit! {
    crate::py_objects::HostNative {
        trait_id: || ::std::any::TypeId::of::<dyn ::lk_agents_abi::Stt>(),
        read: |obj| match obj.cast::<FallbackStt>() {
            Ok(this) => {
                let engine = this.get().0.get().cloned().map(|engine| -> ::std::sync::Arc<dyn ::lk_agents_abi::Stt> { engine });
                crate::py_objects::built(obj, engine, "FallbackStt")
            }
            Err(_) => Ok(crate::py_objects::Taken::Other),
        },
    }
}

type FallbackRecognizeStreamImpl = dyn ::lk_agents_abi::StreamInput<::lk_agents_abi::AudioFrame>;

/// One duplex stream: `push()` input, `recv()` resolves to the next output, `None` at the end.
#[pyclass(frozen, name = "FallbackRecognizeStream", module = "livekit.agents._core")]
pub struct FallbackRecognizeStream(
    ::std::boxed::Box<FallbackRecognizeStreamImpl>,
    ::lk_agents_runtime::net::source::SharedStream<::lk_agents_abi::SpeechEvent>,
);

#[pymethods]
impl FallbackRecognizeStream {
    fn push(&self, py: Python<'_>, item: Bound<'_, PyAny>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let item = crate::generated::records::rtc_frames::audio_frame_from_py(item.as_any())?;
        self.1.admit_input().map_err(|e: ::lk_agents_abi::errors::ProviderError| {
            <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(
                &e,
            )
        })?;
        py.detach(|| ::lk_agents_abi::StreamInput::push(&*self.0, item)).map_err(|e: ::lk_agents_abi::errors::ProviderError| <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(&e))
    }

    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        self.1.admit_input().map_err(|e: ::lk_agents_abi::errors::ProviderError| {
            <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(
                &e,
            )
        })?;
        py.detach(|| ::lk_agents_abi::StreamInput::flush(&*self.0)).map_err(|e: ::lk_agents_abi::errors::ProviderError| <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(&e))
    }

    fn end_input(&self, py: Python<'_>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        self.1.input_failure().map_or(Ok(()), Err).map_err(|e: ::lk_agents_abi::errors::ProviderError| <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(&e))?;
        py.detach(|| ::lk_agents_abi::StreamInput::end_input(&*self.0));
        Ok(())
    }

    fn recv<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        crate::py_streams::recv_native(&self.1, py, |py, item| {
            Ok(crate::generated::records::stt::speech_event_to_py(py, item)?.unbind())
        })
    }

    fn aclose<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        crate::py_streams::close_native(&self.1, py)
    }
}

// Declared in rust/crates/lk-agents-abi/src/stt/inference.rs.
type InferenceSttImpl =
    <crate::generated::implementations::Selected as super::Implementations>::InferenceStt;

fn _extract_inference_stt_new_sample_rate(
    obj: &Bound<'_, PyAny>,
) -> PyResult<InferenceSttNewSampleRateInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<u32>(obj.as_any(), "sample_rate")).map(Some)
    }
}
type InferenceSttNewSampleRateInput = ::std::option::Option<u32>;

fn _extract_inference_stt_stream_start_time_offset(
    obj: &Bound<'_, PyAny>,
) -> PyResult<InferenceSttStreamStartTimeOffsetInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<f64>(obj.as_any(), "start_time_offset")).map(Some)
    }
}
type InferenceSttStreamStartTimeOffsetInput = ::std::option::Option<f64>;

/// The gateway STT behind `inference.STT`. One instance serves every job it is handed to; each
/// connection carries the identity of the job it runs for. As the session's STT it implements the
/// keyterm and conversation hooks.
#[pyclass(frozen, weakref, subclass, name = "InferenceStt", module = "livekit.agents._core")]
pub struct InferenceStt(pub(crate) ::std::sync::OnceLock<::std::sync::Arc<InferenceSttImpl>>);

#[pymethods]
impl InferenceStt {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(
        _args: &Bound<'_, ::pyo3::types::PyTuple>,
        _kwargs: Option<&Bound<'_, ::pyo3::types::PyDict>>,
    ) -> Self {
        Self(::std::sync::OnceLock::new())
    }

    /// A client of `model` (``"provider/model[:language]"``) on the gateway. Starts nothing. The
    /// gateway's URL and key pair resolve from the given values, the environment and the
    /// server's settings. `vad`'s end of speech finalizes the transcript of a model that
    /// endpoints client-side (Speechmatics, OpenAI), which gets a default one from
    /// `vad_models` when none is given; a model that endpoints server-side ignores it.
    #[pyo3(signature = (vad_models, model = None, *, language = None, base_url = None, encoding = None, sample_rate = None, api_key = None, api_secret = None, extra_kwargs = None, fallback = None, conn_options = None, vad = None))]
    fn __init__(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        vad_models: Bound<'_, PyAny>,
        model: ::std::option::Option<::std::string::String>,
        language: ::std::option::Option<::std::string::String>,
        base_url: ::std::option::Option<::std::string::String>,
        encoding: ::std::option::Option<::std::string::String>,
        #[pyo3(from_py_with = _extract_inference_stt_new_sample_rate)]
        sample_rate: InferenceSttNewSampleRateInput,
        api_key: ::std::option::Option<::std::string::String>,
        api_secret: ::std::option::Option<::std::string::String>,
        extra_kwargs: Option<Bound<'_, PyAny>>,
        fallback: Option<Bound<'_, PyAny>>,
        conn_options: Option<Bound<'_, PyAny>>,
        vad: Option<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let once =
            || ::pyo3::exceptions::PyRuntimeError::new_err("InferenceStt.__init__ runs once");
        if slf.get().0.get().is_some() {
            return Err(once());
        }
        let env = crate::process::env();
        let label = crate::py_objects::class_label(slf.as_any())?;
        let events = crate::generated::types::ProviderEventsProxy::weak(slf.as_any())?;
        let vad_models = crate::generated::vad::VadModelsProxy::from_host(vad_models.as_any())?;
        let extra_kwargs = extra_kwargs
            .map(|v| match crate::py_values::value_from_py(v.as_any(), "extra_kwargs")? {
                ::serde_json::Value::Object(map) => Ok(map),
                value => Err(::pyo3::exceptions::PyValueError::new_err(format!(
                    "expected a dict of extra kwargs, got {value}"
                ))),
            })
            .transpose()?;
        let fallback = fallback
            .map(|v| crate::generated::records::inference_stt::fallback_models_from_py(v.as_any()))
            .transpose()?;
        let conn_options = conn_options
            .map(|v| crate::generated::records::connect::api_connect_options_from_py(v.as_any()))
            .transpose()?;
        let vad =
            vad.map(|v| crate::generated::vad::VadProxy::from_host(v.as_any())).transpose()?;
        let out = crate::py_calls::detached(py, || {
            <InferenceSttImpl as ::lk_agents_abi::stt::inference::InferenceStt>::new(
                &env,
                label,
                events,
                vad_models,
                model,
                language,
                base_url,
                encoding,
                sample_rate,
                api_key,
                api_secret,
                extra_kwargs,
                fallback,
                conn_options,
                vad,
            )
        })
        .map_err(|e: ::lk_agents_abi::errors::Invalid| {
            <::lk_agents_abi::errors::Invalid as crate::py_errors::HostException>::to_py_err(&e)
        })?;
        slf.get().0.set(::std::sync::Arc::new(out)).map_err(|_| once())
    }

    /// `"unknown"` without a model.
    #[getter]
    fn model(&self, py: Python<'_>) -> PyResult<::std::string::String> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <InferenceSttImpl as ::lk_agents_abi::stt::inference::InferenceStt>::model(engine)
        });
        ::pyo3::PyResult::Ok(out)
    }

    /// Recomputed from the model, its fallbacks and the extra kwargs.
    #[getter]
    fn capabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <InferenceSttImpl as ::lk_agents_abi::stt::inference::InferenceStt>::capabilities(
                engine,
            )
        });
        crate::generated::records::stt::stt_capabilities_to_py(py, out)
    }

    /// The policy this client was given, which a session or run that supplies none keeps.
    #[pyo3(name = "_core_conn_options")]
    fn conn_options<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <InferenceSttImpl as ::lk_agents_abi::stt::inference::InferenceStt>::conn_options(
                engine,
            )
        });
        crate::generated::records::connect::api_connect_options_to_py(py, out)
    }

    /// Read by later streams, and sent to the open ones as a mid-stream `session.update`. A new
    /// model resolves its VAD again.
    #[pyo3(name = "_core_update_options")]
    #[pyo3(signature = (*, model = None, language = None, extra = None))]
    fn update_options(
        &self,
        py: Python<'_>,
        model: ::std::option::Option<::std::string::String>,
        language: ::std::option::Option<::std::string::String>,
        extra: Option<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let extra = extra
            .map(|v| match crate::py_values::value_from_py(v.as_any(), "extra")? {
                ::serde_json::Value::Object(map) => Ok(map),
                value => Err(::pyo3::exceptions::PyValueError::new_err(format!(
                    "expected a dict of extra kwargs, got {value}"
                ))),
            })
            .transpose()?;
        crate::py_calls::detached(py, || {
            <InferenceSttImpl as ::lk_agents_abi::stt::inference::InferenceStt>::update_options(
                engine, model, language, extra,
            )
        });
        Ok(())
    }

    /// The session's keyterms: a warning once for a model without keyterm prompting, else every
    /// open stream applies them (now if the user is silent, at end of speech if not).
    #[pyo3(name = "_core_update_keyterms")]
    #[pyo3(signature = (keyterms))]
    fn update_keyterms(
        &self,
        py: Python<'_>,
        keyterms: ::std::vec::Vec<::std::string::String>,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        crate::py_calls::detached(py, || {
            <InferenceSttImpl as ::lk_agents_abi::stt::inference::InferenceStt>::update_keyterms(
                engine, keyterms,
            )
        });
        Ok(())
    }

    /// An assistant turn's text, its tail, biases recognition as `agent_context` on a model that
    /// carries it.
    #[pyo3(name = "_core_push_conversation_item")]
    #[pyo3(signature = (role, text))]
    fn push_conversation_item(
        &self,
        py: Python<'_>,
        role: ::std::string::String,
        text: ::std::string::String,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        crate::py_calls::detached(py, || {
            <InferenceSttImpl as ::lk_agents_abi::stt::inference::InferenceStt>::push_conversation_item(engine, &role, &text)
        });
        Ok(())
    }

    /// Opens a stream; its pump opens the socket. `start_time_offset` shifts its timestamps onto
    /// the caller's input timeline.
    #[pyo3(name = "_core_native_stream")]
    #[pyo3(signature = (*, language = None, start_time_offset = None, conn_options = None))]
    fn stream(
        &self,
        py: Python<'_>,
        language: ::std::option::Option<::std::string::String>,
        #[pyo3(from_py_with = _extract_inference_stt_stream_start_time_offset)]
        start_time_offset: InferenceSttStreamStartTimeOffsetInput,
        conn_options: Option<Bound<'_, PyAny>>,
    ) -> PyResult<InferenceSttStream> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let cx = crate::py_calls::entry_cx()?;
        let conn_options = conn_options
            .map(|v| crate::generated::records::connect::api_connect_options_from_py(v.as_any()))
            .transpose()?;
        let out = crate::py_calls::detached(py, || {
            <InferenceSttImpl as ::lk_agents_abi::stt::inference::InferenceStt>::stream(
                engine,
                cx,
                language,
                start_time_offset,
                conn_options,
            )
        })
        .map_err(|e: ::lk_agents_abi::errors::ProviderError| {
            <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(
                &e,
            )
        })?;
        ::pyo3::PyResult::Ok({
            let (sink, source) = out.split();
            InferenceSttStream(
                ::std::boxed::Box::new(sink),
                ::lk_agents_runtime::net::source::SharedStream::new(
                    ::std::boxed::Box::new(source),
                    ::lk_agents_runtime::process::host_clock(),
                ),
            )
        })
    }
}

impl InferenceStt {
    /// The implementation its `__init__` built.
    pub(crate) fn engine(&self) -> PyResult<&::std::sync::Arc<InferenceSttImpl>> {
        self.0.get().ok_or_else(|| crate::py_objects::unbuilt("InferenceStt"))
    }
}

// Wherever the host passes a `::lk_agents_abi::Stt`, an instance of this class is itself once built.
inventory::submit! {
    crate::py_objects::HostNative {
        trait_id: || ::std::any::TypeId::of::<dyn ::lk_agents_abi::Stt>(),
        read: |obj| match obj.cast::<InferenceStt>() {
            Ok(this) => {
                let engine = this.get().0.get().cloned().map(|engine| -> ::std::sync::Arc<dyn ::lk_agents_abi::Stt> { engine });
                crate::py_objects::built(obj, engine, "InferenceStt")
            }
            Err(_) => Ok(crate::py_objects::Taken::Other),
        },
    }
}

type InferenceSttStreamImpl = dyn ::lk_agents_abi::StreamInput<::lk_agents_abi::AudioFrame>;

/// One duplex stream: `push()` input, `recv()` resolves to the next output, `None` at the end.
#[pyclass(frozen, name = "InferenceSttStream", module = "livekit.agents._core")]
pub struct InferenceSttStream(
    ::std::boxed::Box<InferenceSttStreamImpl>,
    ::lk_agents_runtime::net::source::SharedStream<::lk_agents_abi::SpeechEvent>,
);

#[pymethods]
impl InferenceSttStream {
    fn push(&self, py: Python<'_>, item: Bound<'_, PyAny>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let item = crate::generated::records::rtc_frames::audio_frame_from_py(item.as_any())?;
        self.1.admit_input().map_err(|e: ::lk_agents_abi::errors::ProviderError| {
            <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(
                &e,
            )
        })?;
        py.detach(|| ::lk_agents_abi::StreamInput::push(&*self.0, item)).map_err(|e: ::lk_agents_abi::errors::ProviderError| <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(&e))
    }

    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        self.1.admit_input().map_err(|e: ::lk_agents_abi::errors::ProviderError| {
            <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(
                &e,
            )
        })?;
        py.detach(|| ::lk_agents_abi::StreamInput::flush(&*self.0)).map_err(|e: ::lk_agents_abi::errors::ProviderError| <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(&e))
    }

    fn end_input(&self, py: Python<'_>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        self.1.input_failure().map_or(Ok(()), Err).map_err(|e: ::lk_agents_abi::errors::ProviderError| <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(&e))?;
        py.detach(|| ::lk_agents_abi::StreamInput::end_input(&*self.0));
        Ok(())
    }

    fn recv<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        crate::py_streams::recv_native(&self.1, py, |py, item| {
            Ok(crate::generated::records::stt::speech_event_to_py(py, item)?.unbind())
        })
    }

    fn aclose<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        crate::py_streams::close_native(&self.1, py)
    }
}

// Declared in rust/crates/lk-agents-abi/src/stt/stream_adapter.rs.
type SttStreamAdapterImpl =
    <crate::generated::implementations::Selected as super::Implementations>::SttStreamAdapter;

fn _extract_stt_stream_adapter_stream_start_time_offset(
    obj: &Bound<'_, PyAny>,
) -> PyResult<SttStreamAdapterStreamStartTimeOffsetInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<f64>(obj.as_any(), "start_time_offset")).map(Some)
    }
}
type SttStreamAdapterStreamStartTimeOffsetInput = ::std::option::Option<f64>;

/// `stt.StreamAdapter`'s engine as the host builds it; the public class stays Python.
#[pyclass(frozen, weakref, subclass, name = "SttStreamAdapter", module = "livekit.agents._core")]
pub struct SttStreamAdapter(
    pub(crate) ::std::sync::OnceLock<::std::sync::Arc<SttStreamAdapterImpl>>,
);

#[pymethods]
impl SttStreamAdapter {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(
        _args: &Bound<'_, ::pyo3::types::PyTuple>,
        _kwargs: Option<&Bound<'_, ::pyo3::types::PyDict>>,
    ) -> Self {
        Self(::std::sync::OnceLock::new())
    }

    /// The wrapped STT and VAD; each stream binds its own recognition policy.
    #[pyo3(signature = (*, stt, vad))]
    fn __init__(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        stt: Bound<'_, PyAny>,
        vad: Bound<'_, PyAny>,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let once =
            || ::pyo3::exceptions::PyRuntimeError::new_err("SttStreamAdapter.__init__ runs once");
        if slf.get().0.get().is_some() {
            return Err(once());
        }
        let env = crate::process::env();
        let label = crate::py_objects::class_label(slf.as_any())?;
        let events = crate::generated::types::ProviderEventsProxy::weak(slf.as_any())?;
        let stt = crate::generated::stt::SttProxy::from_host(stt.as_any())?;
        let vad = crate::generated::vad::VadProxy::from_host(vad.as_any())?;
        let out = crate::py_calls::detached(py, || {
            <SttStreamAdapterImpl as ::lk_agents_abi::stt::stream_adapter::SttStreamAdapter>::new(
                &env, label, events, stt, vad,
            )
        });
        slf.get().0.set(::std::sync::Arc::new(out)).map_err(|_| once())
    }

    /// Streaming, with the wrapped STT's keyterms and chat context support.
    #[getter]
    fn capabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <SttStreamAdapterImpl as ::lk_agents_abi::stt::stream_adapter::SttStreamAdapter>::capabilities(engine)
        });
        crate::generated::records::stt::stt_capabilities_to_py(py, out)
    }

    /// `_recognize_impl`: the wrapped STT's batch path.
    #[pyo3(name = "_core_native_recognize")]
    #[pyo3(signature = (frames, language = None, conn_options = None))]
    fn recognize<'py>(
        &self,
        py: Python<'py>,
        frames: Bound<'_, PyAny>,
        language: Option<Bound<'_, PyAny>>,
        conn_options: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let cx = crate::py_calls::entry_cx()?;
        let frames = frames.try_iter().and_then(|items| {
            items
                .map(|item| {
                    let item = item?;
                    crate::generated::records::rtc_frames::audio_frame_from_py(item.as_any())
                })
                .collect::<PyResult<Vec<_>>>()
        })?;
        let language = language.map(|v| crate::py_values::str_from_py(v.as_any())).transpose()?;
        let conn_options = conn_options
            .map(|v| crate::generated::records::connect::api_connect_options_from_py(v.as_any()))
            .transpose()?;
        let this = ::std::sync::Arc::clone(engine);
        crate::py_calls::future_into_py(py, async move {
            let out = <SttStreamAdapterImpl as ::lk_agents_abi::stt::stream_adapter::SttStreamAdapter>::recognize(&this, cx, frames, language, conn_options)
                .await.map_err(|e: ::lk_agents_abi::errors::ProviderError| <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(&e))?;
            Python::attach(|py| {
                ::pyo3::IntoPyObjectExt::into_py_any(
                    crate::generated::records::stt::speech_event_to_py(py, out)?,
                    py,
                )
            })
        })
    }

    /// Audio into the VAD, its utterances recognized.
    #[pyo3(name = "_core_native_stream")]
    #[pyo3(signature = (*, language = None, start_time_offset = None, conn_options = None))]
    fn stream<'py>(
        &self,
        py: Python<'py>,
        language: Option<Bound<'_, PyAny>>,
        #[pyo3(from_py_with = _extract_stt_stream_adapter_stream_start_time_offset)]
        start_time_offset: SttStreamAdapterStreamStartTimeOffsetInput,
        conn_options: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let cx = crate::py_calls::entry_cx()?;
        let language = language.map(|v| crate::py_values::str_from_py(v.as_any())).transpose()?;
        let conn_options = conn_options
            .map(|v| crate::generated::records::connect::api_connect_options_from_py(v.as_any()))
            .transpose()?;
        let this = ::std::sync::Arc::clone(engine);
        crate::py_calls::future_into_py(py, async move {
            let out = <SttStreamAdapterImpl as ::lk_agents_abi::stt::stream_adapter::SttStreamAdapter>::stream(&this, cx, language, start_time_offset, conn_options)
                .await.map_err(|e: ::lk_agents_abi::errors::ProviderError| <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(&e))?;
            Python::attach(|py| {
                ::pyo3::IntoPyObjectExt::into_py_any(
                    {
                        let (sink, source) = out.split();
                        SttAdapterStream(
                            ::std::boxed::Box::new(sink),
                            ::lk_agents_runtime::net::source::SharedStream::new(
                                ::std::boxed::Box::new(source),
                                ::lk_agents_runtime::process::host_clock(),
                            ),
                        )
                    },
                    py,
                )
            })
        })
    }
}

impl SttStreamAdapter {
    /// The implementation its `__init__` built.
    pub(crate) fn engine(&self) -> PyResult<&::std::sync::Arc<SttStreamAdapterImpl>> {
        self.0.get().ok_or_else(|| crate::py_objects::unbuilt("SttStreamAdapter"))
    }
}

// Wherever the host passes a `::lk_agents_abi::Stt`, an instance of this class is itself once built.
inventory::submit! {
    crate::py_objects::HostNative {
        trait_id: || ::std::any::TypeId::of::<dyn ::lk_agents_abi::Stt>(),
        read: |obj| match obj.cast::<SttStreamAdapter>() {
            Ok(this) => {
                let engine = this.get().0.get().cloned().map(|engine| -> ::std::sync::Arc<dyn ::lk_agents_abi::Stt> { engine });
                crate::py_objects::built(obj, engine, "SttStreamAdapter")
            }
            Err(_) => Ok(crate::py_objects::Taken::Other),
        },
    }
}

type SttAdapterStreamImpl = dyn ::lk_agents_abi::StreamInput<::lk_agents_abi::AudioFrame>;

/// One duplex stream: `push()` input, `recv()` resolves to the next output, `None` at the end.
#[pyclass(frozen, name = "SttAdapterStream", module = "livekit.agents._core")]
pub struct SttAdapterStream(
    ::std::boxed::Box<SttAdapterStreamImpl>,
    ::lk_agents_runtime::net::source::SharedStream<::lk_agents_abi::SpeechEvent>,
);

#[pymethods]
impl SttAdapterStream {
    fn push(&self, py: Python<'_>, item: Bound<'_, PyAny>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let item = crate::generated::records::rtc_frames::audio_frame_from_py(item.as_any())?;
        self.1.admit_input().map_err(|e: ::lk_agents_abi::errors::ProviderError| {
            <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(
                &e,
            )
        })?;
        py.detach(|| ::lk_agents_abi::StreamInput::push(&*self.0, item)).map_err(|e: ::lk_agents_abi::errors::ProviderError| <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(&e))
    }

    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        self.1.admit_input().map_err(|e: ::lk_agents_abi::errors::ProviderError| {
            <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(
                &e,
            )
        })?;
        py.detach(|| ::lk_agents_abi::StreamInput::flush(&*self.0)).map_err(|e: ::lk_agents_abi::errors::ProviderError| <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(&e))
    }

    fn end_input(&self, py: Python<'_>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        self.1.input_failure().map_or(Ok(()), Err).map_err(|e: ::lk_agents_abi::errors::ProviderError| <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(&e))?;
        py.detach(|| ::lk_agents_abi::StreamInput::end_input(&*self.0));
        Ok(())
    }

    fn recv<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        crate::py_streams::recv_native(&self.1, py, |py, item| {
            Ok(crate::generated::records::stt::speech_event_to_py(py, item)?.unbind())
        })
    }

    fn aclose<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        crate::py_streams::close_native(&self.1, py)
    }
}

// Declared in rust/crates/lk-agents-abi/src/stt/stt.rs.

/// [`::lk_agents_abi::Stt`] over a host `livekit.agents.stt.STT`.
#[derive(Clone)]
pub struct SttProxy {
    host: crate::py_objects::HostObject,
    /// The host's running loop and a copy of its context, captured when it was taken;
    /// none when taken with no running loop: each call then runs in its driving operation's.
    context: ::std::option::Option<::lk_agents_abi::utils::host_ref::HostRef>,
    /// The `notify` calls, delivered in order.
    notifier: crate::py_calls::Notifier,
    instance_id: ::std::option::Option<usize>,
    label: ::std::string::String,
    capabilities: ::lk_agents_abi::SttCapabilities,
    retries_itself: bool,
    conn_options: ::std::option::Option<::lk_agents_abi::ApiConnectOptions>,
    /// Appended to every awaited call once bound.
    conn: ::std::option::Option<::lk_agents_abi::ApiConnectOptions>,
}

impl SttProxy {
    /// A registered native class as itself, any other host object behind this proxy.
    pub fn from_host(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::Stt>> {
        if let Some(native) = crate::py_objects::native::<dyn ::lk_agents_abi::Stt>(obj)? {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, None, true)?))
    }

    /// A host object a call returned, owned, its calls run in a copy of the context that call ran in.
    pub fn in_context(
        obj: &Bound<'_, PyAny>,
        context: &::lk_agents_abi::utils::host_ref::HostRef,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::Stt>> {
        if let Some(native) = crate::py_objects::native::<dyn ::lk_agents_abi::Stt>(obj)? {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, Some(context), true)?))
    }

    /// A host object the core owns (`Box<dyn ..>`), always behind this proxy.
    pub fn owned(obj: &Bound<'_, PyAny>) -> PyResult<::std::boxed::Box<dyn ::lk_agents_abi::Stt>> {
        if crate::py_objects::native::<dyn ::lk_agents_abi::Stt>(obj)?.is_some() {
            return Err(::pyo3::exceptions::PyTypeError::new_err(
                "a native `Stt` is shared, never handed over to be owned",
            ));
        }
        Ok(::std::boxed::Box::new(Self::take(obj, None, true)?))
    }

    fn take(
        obj: &Bound<'_, PyAny>,
        context: ::std::option::Option<&::lk_agents_abi::utils::host_ref::HostRef>,
        owned: bool,
    ) -> PyResult<Self> {
        let host = match owned {
            true => crate::py_objects::HostObject::owned(obj),
            false => crate::py_objects::HostObject::weak(obj)?,
        };
        let context = match context {
            Some(context) => Some(::std::clone::Clone::clone(context)),
            None => crate::py_calls::proxy_context(obj.py()),
        };
        let instance_id = {
            let v = crate::py_calls::read(obj, "_core_instance_id")?;
            if v.is_none() {
                Ok(None)
            } else {
                (crate::py_values::number_from_py::<usize>(v.as_any(), "Stt._core_instance_id"))
                    .map(Some)
            }?
        };
        let label = {
            let v = crate::py_calls::read(obj, "_core_label")?;
            v.extract::<::std::string::String>()?
        };
        let capabilities = {
            let v = crate::py_calls::read(obj, "_core_capabilities")?;
            crate::generated::records::stt::stt_capabilities_from_py(v.as_any())?
        };
        let retries_itself = {
            let v = crate::py_calls::read(obj, "_core_retries_itself")?;
            v.extract::<bool>()?
        };
        let conn_options = {
            let v = crate::py_calls::read(obj, "_core_conn_options")?;
            if v.is_none() {
                Ok(None)
            } else {
                (crate::generated::records::connect::api_connect_options_from_py(v.as_any()))
                    .map(Some)
            }?
        };
        Ok(SttProxy {
            host,
            context,
            notifier: ::std::default::Default::default(),
            instance_id,
            label,
            capabilities,
            retries_itself,
            conn_options,
            conn: None,
        })
    }
}

impl ::lk_agents_abi::Stt for SttProxy {
    fn instance_id(&self) -> ::std::option::Option<usize> {
        ::std::clone::Clone::clone(&self.instance_id)
    }

    fn label(&self) -> ::std::string::String {
        ::std::clone::Clone::clone(&self.label)
    }

    fn capabilities(&self) -> ::lk_agents_abi::SttCapabilities {
        ::std::clone::Clone::clone(&self.capabilities)
    }

    fn read_id(
        &self,
    ) -> ::std::result::Result<::lk_agents_abi::ProviderId, ::lk_agents_abi::errors::HostError>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let context = ::lk_agents_abi::agent::HostContext::host_context(
            &crate::py_calls::calling_context(&self.context),
        )
        .cloned();
        let out = ::lk_agents_runtime::host::call_now(
            &crate::py_calls::Entry,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("_core_id")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::pyo3::Python::attach(|py| {
            let out = match out {
                Ok(out) => out,
                Err(e) => {
                    return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                }
            };
            let o = out.value.bind(py);
            let out = (context
                .as_ref()
                .map(|context| out.returned_context(py, context))
                .transpose()
                .and_then(|context| {
                    crate::py_calls::returning(context, || {
                        crate::generated::records::types::provider_id_from_py(o.as_any())
                    })
                }))
            .map_err(|e| {
                <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(
                    py, &e,
                )
            })?;
            Ok(out)
        })
    }

    fn prewarm(&self, _cx: &::lk_agents_abi::telemetry::Cx) {
        if self.host.gone() {
            return;
        }
        let host = ::std::clone::Clone::clone(&self.host);
        ::lk_agents_runtime::host::notify(
            &self.notifier,
            "Stt._core_prewarm",
            &crate::py_calls::calling_context(&self.context),
            &[],
            false,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("_core_prewarm")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
    }

    fn update_keyterms(&self, keyterms: &[::std::string::String]) {
        if self.host.gone() {
            return;
        }
        let host = ::std::clone::Clone::clone(&self.host);
        let keyterms_arg = keyterms.to_vec();
        ::lk_agents_runtime::host::notify(
            &self.notifier,
            "Stt._core_update_keyterms",
            &crate::py_calls::calling_context(&self.context),
            &[],
            false,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] =
                    [::pyo3::IntoPyObjectExt::into_bound_py_any(keyterms_arg, py)?];
                Ok((
                    host.bind(py)?.getattr("_core_update_keyterms")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
    }

    fn push_conversation_item(&self, role: &str, text: &str) {
        if self.host.gone() {
            return;
        }
        let host = ::std::clone::Clone::clone(&self.host);
        let role_arg = role.to_owned();
        let text_arg = text.to_owned();
        ::lk_agents_runtime::host::notify(
            &self.notifier,
            "Stt._core_push_conversation_item",
            &crate::py_calls::calling_context(&self.context),
            &[],
            false,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 2] = [
                    ::pyo3::IntoPyObjectExt::into_bound_py_any(role_arg, py)?,
                    ::pyo3::IntoPyObjectExt::into_bound_py_any(text_arg, py)?,
                ];
                Ok((
                    host.bind(py)?.getattr("_core_push_conversation_item")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
    }

    fn failed(&self, error: ::lk_agents_abi::errors::ProviderError, recoverable: bool) {
        if self.host.gone() {
            return;
        }
        let host = ::std::clone::Clone::clone(&self.host);
        let error_arg = error;
        let error_arg = match ::pyo3::Python::attach(
            |py| -> ::pyo3::PyResult<::pyo3::Py<::pyo3::PyAny>> {
                Ok((crate::py_errors::ExceptionValue::to_exception(error_arg, py)?).unbind())
            },
        ) {
            Ok(value) => value,
            Err(error) => {
                log::warn!(target: ::lk_agents_abi::LOG_TARGET, (::lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "Stt._core_failed failed");
                return;
            }
        };
        let recoverable_arg = recoverable;
        ::lk_agents_runtime::host::notify(
            &self.notifier,
            "Stt._core_failed",
            &crate::py_calls::calling_context(&self.context),
            &[],
            false,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 2] = [
                    error_arg.into_bound(py),
                    ::pyo3::IntoPyObjectExt::into_bound_py_any(recoverable_arg, py)?,
                ];
                Ok((
                    host.bind(py)?.getattr("_core_failed")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
    }

    fn retries_itself(&self) -> bool {
        ::std::clone::Clone::clone(&self.retries_itself)
    }

    fn with_conn_options(
        &self,
        conn: &::lk_agents_abi::ApiConnectOptions,
    ) -> ::std::option::Option<::std::sync::Arc<dyn ::lk_agents_abi::Stt>> {
        Some(::std::sync::Arc::new(Self {
            conn: Some(::std::clone::Clone::clone(conn)),
            conn_options: Some(::std::clone::Clone::clone(conn)),
            ..::std::clone::Clone::clone(self)
        }))
    }

    fn conn_options(&self) -> ::std::option::Option<::lk_agents_abi::ApiConnectOptions> {
        ::std::clone::Clone::clone(&self.conn_options)
    }

    fn recognize(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
        buffer: &[::lk_agents_abi::AudioFrame],
        language: Option<&::lk_agents_abi::LanguageCode>,
    ) -> ::lk_agents_abi::BoxFuture<
        '_,
        ::std::result::Result<::lk_agents_abi::SpeechEvent, ::lk_agents_abi::errors::ProviderError>,
    > {
        let host = ::std::clone::Clone::clone(&self.host);
        let buffer_arg = buffer.to_vec();
        let language_arg = language.map(::std::borrow::ToOwned::to_owned);
        let bound = ::std::clone::Clone::clone(&self.conn);
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "Stt._core_recognize",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 2] = [
                    ::pyo3::types::PyList::new(
                        py,
                        buffer_arg
                            .into_iter()
                            .map(|x| {
                                crate::generated::records::rtc_frames::audio_frame_to_py(py, x)
                            })
                            .collect::<PyResult<Vec<_>>>()?,
                    )?
                    .into_any(),
                    match language_arg {
                        None => py.None().into_bound(py),
                        Some(x) => crate::py_values::str_to_py(py, &x),
                    },
                ];
                let mut args = args.to_vec();
                if let Some(bound) = bound {
                    args.push(crate::generated::records::connect::api_connect_options_to_py(
                        py, bound,
                    )?);
                }
                Ok((
                    host.bind(py)?.getattr("_core_recognize")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        let context = ::lk_agents_abi::agent::HostContext::host_context(
            &crate::py_calls::calling_context(&self.context),
        )
        .cloned();
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::ProviderError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let out = (context.as_ref().map(|context| out.returned_context(py, context)).transpose().and_then(|context| crate::py_calls::returning(context, || crate::generated::records::stt::speech_event_from_py(o.as_any())))).map_err(|e| <::lk_agents_abi::errors::ProviderError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(out)
            })
        })
    }

    fn stream(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
        language: Option<&::lk_agents_abi::LanguageCode>,
        start_time_offset: ::std::option::Option<f64>,
    ) -> ::lk_agents_abi::BoxFuture<
        '_,
        ::std::result::Result<
            ::std::option::Option<
                ::lk_agents_abi::DuplexStream<
                    ::std::boxed::Box<
                        dyn ::lk_agents_abi::StreamInput<::lk_agents_abi::AudioFrame>,
                    >,
                    ::std::boxed::Box<
                        dyn ::lk_agents_abi::ProviderStream<::lk_agents_abi::SpeechEvent>,
                    >,
                >,
            >,
            ::lk_agents_abi::errors::ProviderError,
        >,
    > {
        let host = ::std::clone::Clone::clone(&self.host);
        let language_arg = language.map(::std::borrow::ToOwned::to_owned);
        let start_time_offset_arg = start_time_offset;
        let bound = ::std::clone::Clone::clone(&self.conn);
        let started = ::lk_agents_runtime::host::call(
            &crate::py_streams::StreamCall,
            "Stt._core_stream",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 2] = [
                    match language_arg {
                        None => py.None().into_bound(py),
                        Some(x) => crate::py_values::str_to_py(py, &x),
                    },
                    ::pyo3::IntoPyObjectExt::into_bound_py_any(start_time_offset_arg, py)?,
                ];
                let mut args = args.to_vec();
                if let Some(bound) = bound {
                    args.push(crate::generated::records::connect::api_connect_options_to_py(
                        py, bound,
                    )?);
                }
                Ok((
                    host.bind(py)?.getattr("_core_stream")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        let context = ::lk_agents_abi::agent::HostContext::host_context(
            &crate::py_calls::calling_context(&self.context),
        )
        .cloned();
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::ProviderError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let Some(context) = context.as_ref() else {
                    return Err(<::lk_agents_abi::errors::ProviderError as crate::py_errors::FromHostErr>::from_host(py, &::pyo3::exceptions::PyRuntimeError::new_err("Stt._core_stream: the call captured no host context")));
                };
                let context = &out.returned_context(py, context).map_err(|e| <::lk_agents_abi::errors::ProviderError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                let o = out.value.bind(py);
                let out = (if o.is_none() { ::pyo3::PyResult::Ok(None) } else { (crate::py_streams::HostStream::duplex(py, o, context, crate::generated::records::rtc_frames::audio_frame_to_py, |o| crate::generated::records::stt::speech_event_from_py(o.as_any()), ::lk_agents_runtime::process::host_clock()).map(|stream| { let (sink, source) = stream.split(); ::lk_agents_abi::DuplexStream::new(::std::boxed::Box::new(sink) as ::std::boxed::Box<dyn ::lk_agents_abi::StreamInput<::lk_agents_abi::AudioFrame>>, ::std::boxed::Box::new(source) as ::std::boxed::Box<dyn ::lk_agents_abi::ProviderStream<::lk_agents_abi::SpeechEvent>>) })).map(Some) }).map_err(|e| <::lk_agents_abi::errors::ProviderError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(out)
            })
        })
    }
}
