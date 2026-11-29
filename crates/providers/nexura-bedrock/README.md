# nexura-bedrock

AWS Bedrock Runtime client for the Nexura Rust ecosystem, with **no AWS SDK**: a built-in SigV4 signer
and an AWS event-stream decoder.

```rust
use nexura_bedrock::{BedrockChat, BedrockConfig, BedrockEmbeddings, AwsCredentials};
use nexura_core::prelude::*;

// From env: AWS_BEARER_TOKEN_BEDROCK (API key) or AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY /
// AWS_SESSION_TOKEN, plus AWS_REGION / AWS_DEFAULT_REGION.
let chat = BedrockChat::new(BedrockConfig::builder("us.anthropic.claude-3-5-haiku-20241022-v1:0").build()?);
let explicit = BedrockConfig::builder("amazon.nova-pro-v1:0")
    .region("us-east-1")
    .credentials(AwsCredentials::new("AKIA...", "secret").with_session_token("token"))
    .build()?;
let emb = BedrockEmbeddings::new(BedrockConfig::builder("amazon.titan-embed-text-v2:0").build()?)?;
```

## Features

- **SigV4** (`sigv4::sign_request`): canonical request (method, double-encoded path, sorted query,
  lowercase trimmed headers), string to sign, HMAC-SHA256 key derivation (`hmac` + `sha2`), `x-amz-date`,
  `x-amz-content-sha256`, `x-amz-security-token` (signed), `Authorization` header. Service name `bedrock`.
  Verified against the AWS SigV4 test-suite vector `get-vanilla` (signature
  `5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31`) and the documented IAM `ListUsers`
  example (signing key and signature).
- **Auth selection**: explicit credentials, explicit bearer API key, or env. `AWS_BEARER_TOKEN_BEDROCK`
  takes precedence over access keys. Region from `.region()`, `AWS_REGION`, `AWS_DEFAULT_REGION`.
  Endpoint `https://bedrock-runtime.{region}.amazonaws.com` (override with `.base_url()`).
- Model ids, ARNs and inference profiles are percent-encoded into the URL (`:` -> `%3A`, `/` -> `%2F`).
- `BedrockChat` over `POST /model/{id}/converse`: `system`, `messages` (text, image, document, `toolUse`,
  `toolResult` with `status: error`, replayed `reasoningContent`; consecutive same-role turns merged so
  parallel tool results share one user message), `toolConfig` (`toolSpec.inputSchema.json`, `toolChoice`
  auto/any/tool), `inferenceConfig` (`maxTokens`, `temperature`, `topP`, `stopSequences`),
  `additionalModelRequestFields` (`thinking` budget, `top_k`, configured defaults), `outputConfig.textFormat`
  JSON-schema structured output, `cachePoint` blocks from `CachePolicy`, S3 attachments, `extra` merged last.
- Responses: text, `toolUse`, `reasoningContent` (kept in `provider_data["bedrock_reasoning"]`),
  `stopReason` mapping, usage (`prompt_tokens` includes cache read/write tokens).
- **`/converse-stream`**: binary event-stream decoding (prelude length / headers length / prelude CRC32,
  headers, payload, message CRC32, own CRC32 implementation), `messageStart`, `contentBlockStart`
  (toolUse), `contentBlockDelta` (text, toolUse input, reasoningContent), `contentBlockStop`,
  `messageStop`, `metadata` (usage), and exception events (`throttlingException`, `validationException`,
  `modelStreamErrorException`, `serviceUnavailableException`, `internalServerException`).
- `BedrockEmbeddings` over `InvokeModel`: Amazon Titan (`inputText`, `dimensions`, `normalize`; one call per
  text) and Cohere Embed v3/v4 (`texts`, `input_type`, `embedding_types`, `output_dimension`, batches of 96).
- Errors (`x-amzn-errortype` header, body `message`): `ThrottlingException` -> rate limit,
  `ServiceQuotaExceededException` -> quota, `AccessDenied`/`UnrecognizedClient`/`ExpiredToken`/signature
  errors -> auth, `ValidationException` -> context length when the message says "too long", else client,
  `ModelNotReady`/`ServiceUnavailable`/`InternalServer`/`ModelTimeout`/`ModelError` -> server. Credentials
  are redacted from messages.

## InvokeModel embeddings (model-family dispatch)

`BedrockEmbeddings` picks the body from the model id (substring match, so `us.` profiles and ARNs work):
`titan-embed-image` (Titan Multimodal G1, text input, `embeddingConfig.outputEmbeddingLength`, errors from the
`message` field), `amazon.titan-embed` (v1/v2), `amazon.nova*embed*` (Nova Multimodal Embeddings,
`SINGLE_EMBEDDING`, `GENERIC_INDEX` for documents / `TEXT_RETRIEVAL` for queries, default 3072 dimensions;
`schemaVersion` is sent as in LiteLLM although the AWS example omits it) and `cohere.embed` (v3/v4). One-text-per-call
families run four calls in parallel and keep input order. Usage is only reported when the API returns it
(`inputTextTokenCount`); nothing is estimated. Docs: Titan MM
<https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-embed-mm.html>, Nova
<https://docs.aws.amazon.com/nova/latest/userguide/nova-embeddings.html>.

## Rerank

`BedrockRerank::new(BedrockConfig)` implements `RerankModel` over the Agent Runtime
`POST https://bedrock-agent-runtime.{region}.amazonaws.com/rerank` (SigV4, signing name `bedrock`; Bedrock API keys
are rejected). The model id (`amazon.rerank-v1:0`, `cohere.rerank-v3-5:0`) becomes a foundation-model ARN
(partition-aware) unless an ARN is given. Results go through `RerankResult::normalize`; no usage/search units are
invented. Docs: <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent-runtime_Rerank.html>.

## SageMaker (`nexura_bedrock::sagemaker`)

SigV4 service `sagemaker`, host `runtime.sagemaker.{region}.amazonaws.com` (`.com.cn` in China),
`POST /endpoints/{name}/invocations` or `/invocations-response-stream`, optional
`X-Amzn-SageMaker-Inference-Component`. `SageMakerConfig::builder(endpoint)` reads `AWS_ACCESS_KEY_ID`,
`AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN` and `AWS_REGION`/`AWS_REGION_NAME`/`AWS_DEFAULT_REGION`.

- `SageMakerCompletion` (`sagemaker`): TGI `{"inputs","parameters"}` (0 temperature -> 0.01, `max_new_tokens` >= 1),
  response `generation`/`generated_text` (a prompt echo starting with `<s>` is stripped), streaming through the AWS
  event stream (PayloadPart payload = raw container bytes, re-assembled across arbitrary cuts including mid-UTF-8,
  SSE `data:` framing optional, `ModelStreamError`/`InternalStreamFailure` and in-band error records mapped).
  Prompt building is a pluggable `PromptFormatter` (`plain_prompt` default, `chatml_prompt`).
- `SageMakerChat` (`sagemaker_chat`): OpenAI/Messages-API containers, reusing `nexura-openai`'s body and
  response/stream parsing through a SigV4 + event-stream transport adapter (new dependency on `nexura-openai`).
- `SageMakerEmbeddings`: HF TEI `inputs`, Cohere `texts`/`input_type`, OpenAI `input` flavours.

Docs: <https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpoint.html> and
<https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpointWithResponseStream.html>.
Verified with MockTransport only (signed request re-computation, bodies, streams, errors); no live AWS calls.

## Verified vs not

Request/response shapes were checked against the Converse, ConverseStream, OutputFormat and model-parameter
pages of the Bedrock docs (URLs in the module docs). 47 unit tests over `MockTransport` assert signed
headers (re-signing the captured wire request), bodies, URLs and stream assembly. Nothing ran against live
AWS. The event-stream header/CRC layout is from the public AWS event-stream spec and is covered by
round-trip and corruption tests only.

## Not supported

Temporary credential discovery (profiles, IMDS, SSO, web identity), guardrails config beyond `extra`,
`reasoning_effort`/`outputConfig.effort`, `seed`/penalties (Converse has no field; ignored), InvokeModel
chat bodies, image/video/audio embeddings (Titan multimodal and Nova are text-input only), TwelveLabs Marengo and
async `StartAsyncInvoke` embeddings, Titan v2 `embeddingTypes` (binary), SageMaker Voyage-shaped embedding
containers and `sagemaker_nova`, Hugging Face `chat_template` rendering for SageMaker TGI (supply a prompt formatter).
