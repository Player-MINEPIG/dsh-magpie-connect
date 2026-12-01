/**
 * Harness GenerateOptions -> pi-ai Context conversion, with image support.
 *
 * Text-only requests convert synchronously (`toPiContext`); requests carrying
 * durable image blocks resolve bytes through the harness attachment service
 * (`toPiContextWithImages`, async). pi-ai then encodes images as OpenAI
 * `image_url` (completions) or `input_image` (responses) parts.
 */

import { modelApiForEntry } from './catalog.ts'

export interface ImageAttachmentRef {
  attachmentId: string
  mediaType: string
  bytes: number
  width: number
  height: number
  name?: string
}

export interface FileAttachmentRef {
  attachmentId: string
  name: string
  bytes: number
}

export interface HarnessTool {
  name: string
  description: string
  parameters: unknown
}

export type HarnessBlock =
  | { type: 'text'; text: string }
  | { type: 'reasoning'; text: string }
  | { type: 'tool-call'; id: string; name: string; arguments: string }
  | { type: 'image'; attachment: ImageAttachmentRef; offloaded?: true; [key: string]: unknown }
  | { type: 'file'; attachment: FileAttachmentRef; [key: string]: unknown }
  | { type: 'tool-result'; toolCallId: string; content: HarnessBlock[]; isError?: boolean; [key: string]: unknown }
  | { type: string; [key: string]: unknown }

export interface HarnessMessage {
  role: 'system' | 'user' | 'assistant' | 'tool' | 'developer'
  content: HarnessBlock[]
  source?: { kind: string; provider?: string; model?: string; callId?: string; [key: string]: unknown }
  toolCallId?: string
  isError?: boolean
  [key: string]: unknown
}

export interface HarnessGenerateOptions {
  provider: string
  model: string
  messages: HarnessMessage[]
  system?: string
  tools?: HarnessTool[]
  maxTokens?: number
  temperature?: number
  reasoningEffort?: string
  signal?: AbortSignal
  /** Declared auxiliary request purpose (e.g. `compaction`); absent for ordinary turns. */
  purpose?: string
  [key: string]: unknown
}

/** pi-ai message vocabulary (subset we emit). */
export type PiMessage =
  | { role: 'user'; content: string | PiContentBlock[]; timestamp: number }
  | {
      role: 'assistant'
      content: PiAssistantBlock[]
      api: 'openai-completions' | 'openai-responses'
      provider: string
      model: string
      usage: PiUsage
      stopReason: 'stop' | 'toolUse'
      timestamp: number
    }
  | { role: 'toolResult'; toolCallId: string; toolName: string; content: PiContentBlock[]; isError: boolean; timestamp: number }

export type PiAssistantBlock =
  | { type: 'text'; text: string }
  | { type: 'thinking'; thinking: string }
  | { type: 'toolCall'; id: string; name: string; arguments: Record<string, unknown> }

export type PiContentBlock = { type: 'text'; text: string } | { type: 'image'; data: string; mimeType: string }

export interface PiUsage {
  input: number
  output: number
  cacheRead: number
  cacheWrite: number
  totalTokens: number
  cost: { input: number; output: number; cacheRead: number; cacheWrite: number; total: number }
}

export interface PiTool {
  name: string
  description: string
  parameters: unknown
}

export interface PiContext {
  systemPrompt?: string
  messages: PiMessage[]
  tools?: PiTool[]
}

/** Attachment service surface we consume (structural subset of dsh-attachment). */
export interface AttachmentStore {
  readImageRequest(
    ref: ImageAttachmentRef,
    target: ReturnType<typeof requestImageTarget>,
    signal?: AbortSignal,
  ): Promise<{ data: Uint8Array; mediaType: string; bytes: number; width: number; height: number }>
}

export interface RequestImageVersion {
  data: Uint8Array
  mediaType: string
  bytes: number
  width: number
  height: number
}

const MIB = 1024 * 1024

function imageLimits(model: string, count: number) {
  if (/^(?:deepseek\/)?deepseek-(?:flash|v4-flash-vision-exp)(?:-|$)/i.test(model)) {
    return { bodyBytes: 48 * MIB, imageBytes: 32 * MIB, edge: count >= 15 ? 4096 : 8192, count: 600 }
  }
  if (/^(?:(?:codex|openai|vercel\/openai)\/)?gpt-/i.test(model)) {
    return { bodyBytes: 512_000_000, imageBytes: Infinity, edge: 65535, count: 1500 }
  }
  // Group aliases can switch providers on each call. Magpie owns their limits.
  return { bodyBytes: Infinity, imageBytes: Infinity, edge: Infinity, count: Infinity }
}

export function zeroUsage(): PiUsage {
  return {
    input: 0,
    output: 0,
    cacheRead: 0,
    cacheWrite: 0,
    totalTokens: 0,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
  }
}

function parseArguments(raw: string): Record<string, unknown> {
  if (typeof raw !== 'string' || raw.length === 0) return {}
  try {
    const parsed = JSON.parse(raw) as unknown
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as Record<string, unknown>) : { value: parsed }
  } catch {
    return { raw }
  }
}

/** Images that will actually be serialized, including repeated references on the wire. */
function* retainedImages(messages: readonly HarnessMessage[]) {
  function* inBlocks(blocks: readonly HarnessBlock[]): Generator<ImageAttachmentRef> {
    for (const block of blocks) {
      if (block.type === 'image') {
        const image = block as Extract<HarnessBlock, { type: 'image' }>
        if (!image.offloaded) yield image.attachment
      }
    }
  }
  for (const message of messages) {
    if (message.role !== 'user' && message.role !== 'tool') continue
    yield* inBlocks(message.content)
    if (message.role === 'user') {
      for (const block of message.content) {
        if (block.type === 'tool-result') yield* inBlocks((block as Extract<HarnessBlock, { type: 'tool-result' }>).content)
      }
    }
  }
}

export function contentHasImage(messages: readonly HarnessMessage[]): boolean {
  return !retainedImages(messages).next().done
}

export function requestImageTarget(ref: ImageAttachmentRef, edge = Infinity, byteLimit = ref.bytes, patchLimit?: number) {
  const longSide = Math.max(ref.width, ref.height)
  const dimensions = (side: number) => ({
    width: Math.max(1, Math.floor(ref.width * (side / longSide))),
    height: Math.max(1, Math.floor(ref.height * (side / longSide))),
  })
  let hi = Math.min(edge, longSide)
  let lo = 1
  if (patchLimit !== undefined) {
    // Find the largest aspect-preserving size whose rounded 32px grid fits.
    while (lo < hi) {
      const mid = Math.ceil((lo + hi) / 2)
      const { width, height } = dimensions(mid)
      if (Math.ceil(width / 32) * Math.ceil(height / 32) <= patchLimit) lo = mid
      else hi = mid - 1
    }
  }
  return {
    ...dimensions(hi),
    maxBytes: byteLimit, // Older DSH attachment services read this field.
    maxImageBytes: byteLimit,
    imageTargetBytes: byteLimit,
  }
}

function imageHandleText(ref: ImageAttachmentRef, version: RequestImageVersion): string {
  const name = ref.name ?? `attachment ${String(ref.attachmentId).slice(0, 12)}`
  return `Image ${name}; request preview ${version.width}x${version.height}px.`
}

function offloadedImageText(ref: ImageAttachmentRef): string {
  const name = ref.name ?? `attachment ${String(ref.attachmentId).slice(0, 12)}`
  return `[image omitted (offloaded); ${name}]`
}

function toBase64(data: Uint8Array): string {
  return Buffer.from(data.buffer, data.byteOffset, data.byteLength).toString('base64')
}

/**
 * Resolve every retained image to request bytes. Offloaded occurrences need
 * no bytes (placeholder text only) and are skipped here.
 */
export async function prepareRequestImages(
  messages: readonly HarnessMessage[],
  attachments: AttachmentStore,
  signal?: AbortSignal,
  { model, system, tools }: Pick<HarnessGenerateOptions, 'model' | 'system' | 'tools'> = { model: '' },
): Promise<Map<string, RequestImageVersion>> {
  const occurrences = [...retainedImages(messages)]
  const limits = imageLimits(model, occurrences.length)
  if (occurrences.length > limits.count) throw new Error(`Magpie: ${model} accepts at most ${limits.count} images per request.`)
  const patchLimit = /^(?:(?:codex|openai|vercel\/openai)\/)?gpt-6(?:[.-]|$)/i.test(model) ? 30_000 : undefined
  const refs = new Map(occurrences.map(ref => [ref.attachmentId, ref]))
  const wanted = occurrences.reduce((sum, ref) => sum + Math.min(ref.bytes, limits.imageBytes), 0)
  // The wire body includes conversation text, tools, JSON framing and padded base64.
  const envelopeBytes = Number.isFinite(limits.bodyBytes)
    ? Buffer.byteLength(JSON.stringify({ messages, system, tools })) + 1024 + 256 * occurrences.length
    : 0
  const available = Math.floor((limits.bodyBytes - envelopeBytes) / 4) * 3 - 2 * occurrences.length
  if (available < occurrences.length) throw new Error(`Magpie: conversation leaves no image space in the ${model} request body.`)
  const share = Math.min(1, available / Math.max(1, wanted))
  const versions = new Map<string, RequestImageVersion>()
  await Promise.all(
    [...refs.values()].map(async (ref) => {
      const bytes = Math.max(1, Math.floor(Math.min(ref.bytes, limits.imageBytes) * share))
      const prepared = await attachments.readImageRequest(ref, requestImageTarget(ref, limits.edge, bytes, patchLimit), signal)
      versions.set(ref.attachmentId, {
        data: prepared.data,
        mediaType: prepared.mediaType,
        bytes: prepared.bytes,
        width: prepared.width,
        height: prepared.height,
      })
    }),
  )
  return versions
}

/** User/tool-result content with images resolved to handle text + bytes. */
export function userContentWithImages(
  blocks: HarnessBlock[],
  requestImages: Map<string, RequestImageVersion>,
): string | PiContentBlock[] {
  const content: PiContentBlock[] = []
  for (const block of blocks) {
    switch (block.type) {
      case 'text':
        if ((block as { text: string }).text.length > 0) content.push({ type: 'text', text: (block as { text: string }).text })
        break
      case 'image': {
        const image = block as Extract<HarnessBlock, { type: 'image' }>
        if (image.offloaded === true) {
          content.push({ type: 'text', text: offloadedImageText(image.attachment) })
          break
        }
        const version = requestImages.get(image.attachment.attachmentId)
        if (!version) {
          content.push({ type: 'text', text: offloadedImageText(image.attachment) })
          break
        }
        content.push({ type: 'text', text: imageHandleText(image.attachment, version) })
        content.push({ type: 'image', data: toBase64(version.data), mimeType: version.mediaType })
        break
      }
      case 'file': {
        const file = block as Extract<HarnessBlock, { type: 'file' }>
        content.push({ type: 'text', text: `[file: ${file.attachment.name} (${file.attachment.bytes} bytes)]` })
        break
      }
      case 'tool-result':
        content.push({ type: 'text', text: toolResultText((block as { content: HarnessBlock[] }).content) || '(no output)' })
        break
      default:
        break
    }
  }
  if (content.every((block) => block.type === 'text')) return content.map((block) => (block as { text: string }).text).join('')
  return content
}

function toPiAssistant(
  message: HarnessMessage,
  providerId: string,
  api: 'openai-completions' | 'openai-responses' = 'openai-completions',
): Extract<PiMessage, { role: 'assistant' }> {
  const content: PiAssistantBlock[] = []
  for (const block of message.content) {
    switch (block.type) {
      case 'text':
        content.push({ type: 'text', text: (block as { text: string }).text })
        break
      case 'reasoning':
        content.push({ type: 'thinking', thinking: (block as { text: string }).text })
        break
      case 'tool-call': {
        const call = block as { id: string; name: string; arguments: string }
        content.push({ type: 'toolCall', id: call.id, name: call.name, arguments: parseArguments(call.arguments) })
        break
      }
      case 'image':
        throw new Error('dsh-magpie-connect: assistant image output cannot be replayed to the model')
      default:
        break
    }
  }
  const source = message.source
  return {
    role: 'assistant',
    content,
    api,
    provider: source?.kind === 'model' && typeof source.provider === 'string' ? source.provider : providerId,
    model: source?.kind === 'model' && typeof source.model === 'string' ? source.model : providerId,
    usage: zeroUsage(),
    stopReason: content.some((block) => block.type === 'toolCall') ? 'toolUse' : 'stop',
    timestamp: 0,
  }
}

function flattenText(message: HarnessMessage): string {
  return message.content
    .filter((block) => block.type === 'text')
    .map((block) => (block as { text: string }).text)
    .join('')
}

function toolResultText(blocks: HarnessBlock[]): string {
  return blocks
    .map((block) => (block.type === 'text' ? (block as { text: string }).text : block.type === 'tool-result' ? toolResultText((block as { content: HarnessBlock[] }).content) : ''))
    .join('')
}

function toolsOf(options: HarnessGenerateOptions): PiTool[] | undefined {
  const tools = options.tools?.map((tool) => ({ name: tool.name, description: tool.description, parameters: tool.parameters }))
  return tools && tools.length > 0 ? tools : undefined
}

function assistantApiFor(options: HarnessGenerateOptions, entryEndpoints: readonly string[]): 'openai-completions' | 'openai-responses' {
  void options
  return modelApiForEntry(entryEndpoints)
}

/**
 * Text-only conversion (no image bytes needed). Images without resolved
 * bytes cannot be sent — callers must route image-bearing requests through
 * `toPiContextWithImages` instead.
 */
export function toPiContext(options: HarnessGenerateOptions, entryEndpoints: readonly string[] = []): PiContext {
  const providerId = options.provider
  const assistantApi = assistantApiFor(options, entryEndpoints)
  const toolNames = new Map<string, string>()
  const messages: PiMessage[] = []
  for (const message of options.messages) {
    if (message.role === 'system') {
      const text = flattenText(message)
      if (text.length > 0) messages.push({ role: 'user', content: text, timestamp: 0 })
      continue
    }
    if (message.role === 'assistant') {
      const assistant = toPiAssistant(message, providerId, assistantApi)
      for (const block of assistant.content) {
        if (block.type === 'toolCall') toolNames.set(block.id, block.name)
      }
      messages.push(assistant)
      continue
    }
    if (message.role === 'developer') continue
    if (message.role === 'tool') {
      const text = flattenText(message)
      messages.push({
        role: 'toolResult',
        toolCallId: message.toolCallId ?? '',
        toolName: message.toolCallId ? (toolNames.get(message.toolCallId) ?? 'unknown') : 'unknown',
        content: [{ type: 'text', text: text || '(no output)' }],
        isError: message.isError ?? false,
        timestamp: 0,
      })
      continue
    }
    for (const block of message.content) {
      if (block.type === 'image' && !(block as { offloaded?: boolean }).offloaded) {
        throw new Error('dsh-magpie-connect: image input requires the attachment service (use toPiContextWithImages)')
      }
      if (block.type === 'file') {
        // Files are projected to handle text by the harness; keep a stable
        // placeholder when one arrives unprojected.
        continue
      }
    }
    const text = flattenText(message)
    const fileText = message.content
      .filter((block) => block.type === 'file')
      .map((block) => `[file: ${(block as Extract<HarnessBlock, { type: 'file' }>).attachment.name}]`)
      .join('\n')
    const omitted = message.content.filter((block): block is Extract<HarnessBlock, { type: 'image' }> => block.type === 'image' && block.offloaded === true)
    const combined = [text, fileText, ...omitted.map(block => offloadedImageText(block.attachment))].filter((part) => part.length > 0).join('\n')
    const results = message.content.filter((block) => block.type === 'tool-result') as Array<
      Extract<HarnessBlock, { type: 'tool-result' }>
    >
    if (combined.length > 0 || results.length === 0) {
      messages.push({ role: 'user', content: combined, timestamp: 0 })
    }
    for (const result of results) {
      messages.push({
        role: 'toolResult',
        toolCallId: result.toolCallId,
        toolName: toolNames.get(result.toolCallId) ?? 'unknown',
        content: [{ type: 'text', text: toolResultText(result.content) || '(no output)' }],
        isError: result.isError ?? false,
        timestamp: 0,
      })
    }
  }
  const context: PiContext = { messages }
  if (typeof options.system === 'string' && options.system.length > 0) context.systemPrompt = options.system
  const tools = toolsOf(options)
  if (tools) context.tools = tools
  return context
}

/**
 * Image-aware conversion: retained images resolve to request bytes via the
 * attachment service; offloaded images become placeholder text.
 */
export async function toPiContextWithImages(
  options: HarnessGenerateOptions,
  attachments: AttachmentStore,
  entryEndpoints: readonly string[] = [],
): Promise<PiContext> {
  const providerId = options.provider
  const assistantApi = assistantApiFor(options, entryEndpoints)
  const requestImages = await prepareRequestImages(options.messages, attachments, options.signal, options)
  const toolNames = new Map<string, string>()
  const messages: PiMessage[] = []
  for (const message of options.messages) {
    if (message.role === 'system') {
      const text = flattenText(message)
      if (text.length > 0) messages.push({ role: 'user', content: text, timestamp: 0 })
      continue
    }
    if (message.role === 'assistant') {
      const assistant = toPiAssistant(message, providerId, assistantApi)
      for (const block of assistant.content) {
        if (block.type === 'toolCall') toolNames.set(block.id, block.name)
      }
      messages.push(assistant)
      continue
    }
    if (message.role === 'developer') continue
    if (message.role === 'tool') {
      messages.push({
        role: 'toolResult',
        toolCallId: message.toolCallId ?? '',
        toolName: message.toolCallId ? (toolNames.get(message.toolCallId) ?? 'unknown') : 'unknown',
        content: userContentToBlocks(message.content, requestImages),
        isError: message.isError ?? false,
        timestamp: 0,
      })
      continue
    }
    const content = userContentWithImages(message.content, requestImages)
    const results = message.content.filter((block) => block.type === 'tool-result') as Array<
      Extract<HarnessBlock, { type: 'tool-result' }>
    >
    // userContentWithImages already folds nested tool-results to text; emit
    // first-class toolResult messages for pi-ai tool continuity.
    if (typeof content === 'string' ? content.length > 0 || results.length === 0 : true) {
      messages.push({ role: 'user', content, timestamp: 0 })
    } else if (typeof content === 'string' && content.length === 0 && results.length === 0) {
      messages.push({ role: 'user', content, timestamp: 0 })
    }
    for (const result of results) {
      messages.push({
        role: 'toolResult',
        toolCallId: result.toolCallId,
        toolName: toolNames.get(result.toolCallId) ?? 'unknown',
        content: userContentToBlocks(result.content, requestImages),
        isError: result.isError ?? false,
        timestamp: 0,
      })
    }
  }
  const context: PiContext = { messages }
  if (typeof options.system === 'string' && options.system.length > 0) context.systemPrompt = options.system
  const tools = toolsOf(options)
  if (tools) context.tools = tools
  return context
}

function userContentToBlocks(blocks: HarnessBlock[], requestImages: Map<string, RequestImageVersion>): PiContentBlock[] {
  const converted = userContentWithImages(blocks, requestImages)
  if (typeof converted === 'string') return [{ type: 'text', text: converted || '(no output)' }]
  return converted.length > 0 ? converted : [{ type: 'text', text: '(no output)' }]
}
