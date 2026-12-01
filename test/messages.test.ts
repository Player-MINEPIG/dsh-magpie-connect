import test from 'node:test'
import assert from 'node:assert/strict'
import {
  contentHasImage,
  requestImageTarget,
  toPiContext,
  toPiContextWithImages,
  type HarnessGenerateOptions,
  type HarnessMessage,
} from '../src/adapter/messages.ts'

function options(overrides: Partial<HarnessGenerateOptions> = {}): HarnessGenerateOptions {
  return { provider: 'dsh-magpie-connect', model: 'magpie-model', messages: [], ...overrides }
}

function imageMessage(): HarnessMessage {
  return {
    role: 'user',
    content: [
      { type: 'text', text: 'what is this?' },
      {
        type: 'image',
        attachment: { attachmentId: 'abc123', mediaType: 'image/png', bytes: 100, width: 800, height: 600, name: 'shot.png' },
      },
    ],
  }
}

const fakeAttachments = {
  async readImageRequest(ref: { attachmentId: string; mediaType: string; width: number; height: number }) {
    return { data: new Uint8Array([1, 2, 3]), mediaType: ref.mediaType, bytes: 3, width: ref.width, height: ref.height }
  },
}

test('system messages and options.system feed the system prompt', () => {
  const context = toPiContext(
    options({
      system: 'be helpful',
      messages: [{ role: 'system', content: [{ type: 'text', text: 'be helpful' }] }],
    }),
  )
  assert.equal(context.systemPrompt, 'be helpful')
  assert.equal(context.messages.length, 1)
  assert.deepEqual(context.messages[0], { role: 'user', content: 'be helpful', timestamp: 0 })
})

test('tool results become toolResult messages with the name from the prior toolCall', () => {
  const messages: HarnessMessage[] = [
    { role: 'user', content: [{ type: 'text', text: 'run it' }] },
    { role: 'assistant', content: [{ type: 'tool-call', id: 'call_1', name: 'shell', arguments: '{"cmd":"ls"}' }] },
    { role: 'user', content: [{ type: 'tool-result', toolCallId: 'call_1', content: [{ type: 'text', text: 'file.txt' }], isError: false }] },
  ]
  const context = toPiContext(options({ messages }))
  assert.equal(context.messages.length, 3)
  const toolResult = context.messages[2]
  assert.equal(toolResult?.role, 'toolResult')
  assert.deepEqual((toolResult as { content: unknown }).content, [{ type: 'text', text: 'file.txt' }])
})

test('assistant history replays text, thinking and tool calls with parsed arguments', () => {
  const messages: HarnessMessage[] = [
    {
      role: 'assistant',
      content: [
        { type: 'text', text: 'thinking out loud' },
        { type: 'reasoning', text: 'internal scratch' },
        { type: 'tool-call', id: 't1', name: 'calc', arguments: '{"a":1}' },
      ],
      source: { kind: 'model', provider: 'dsh-magpie-connect', model: 'm' },
    },
  ]
  const context = toPiContext(options({ messages }))
  const assistant = context.messages[0]
  assert.equal(assistant?.role, 'assistant')
  assert.deepEqual((assistant as { content: unknown }).content, [
    { type: 'text', text: 'thinking out loud' },
    { type: 'thinking', thinking: 'internal scratch' },
    { type: 'toolCall', id: 't1', name: 'calc', arguments: { a: 1 } },
  ])
})

test('assistant images cannot be replayed', () => {
  assert.throws(
    () =>
      toPiContext(
        options({
          messages: [{ role: 'assistant', content: [{ type: 'image' as never, attachment: {} as never } as never] }],
        }),
      ),
    /image/,
  )
})

test('text-only conversion refuses image blocks without resolved bytes', () => {
  assert.throws(() => toPiContext(options({ messages: [imageMessage()] })), /attachment service/)
})

test('contentHasImage detects retained images and ignores offloaded ones', () => {
  assert.equal(contentHasImage([imageMessage()]), true)
  assert.equal(contentHasImage([{ role: 'user', content: [{ type: 'text', text: 'hi' }] }]), false)
  assert.equal(
    contentHasImage([
      { role: 'user', content: [{ type: 'image', attachment: { attachmentId: 'x', mediaType: 'image/png', bytes: 1, width: 1, height: 1 }, offloaded: true }] },
    ]),
    false,
  )
})

test('image requests use the selected route and count repeated images in the body budget', async () => {
  const ref = { attachmentId: 'a', mediaType: 'image/png', bytes: 40 * 1024 ** 2, width: 12000, height: 6000 }
  async function target(model: string, count: number) {
    const messages: HarnessMessage[] = [{ role: 'user', content: Array.from({ length: count }, () => ({ type: 'image', attachment: ref })) }]
    const targets: ReturnType<typeof requestImageTarget>[] = []
    await toPiContextWithImages(options({ model, messages }), {
      async readImageRequest(image, policy) {
        targets.push(policy)
        return fakeAttachments.readImageRequest(image)
      },
    })
    assert.equal(targets.length, 1)
    const [result] = targets
    assert.ok(result)
    assert.equal(result.maxBytes, result.maxImageBytes)
    assert.equal(result.imageTargetBytes, result.maxImageBytes)
    return result
  }
  const flash = await target('deepseek/deepseek-flash', 1)
  assert.deepEqual([flash.width, flash.height, flash.maxImageBytes], [8192, 4096, 32 * 1024 ** 2])
  for (const count of [14, 15]) {
    const policy = await target('deepseek/deepseek-flash', count)
    assert.equal(policy.width, count === 14 ? 8192 : 4096)
    assert.ok(count * 4 * Math.ceil(policy.maxImageBytes / 3) < 48 * 1024 ** 2)
  }
  const gpt = await target('codex/gpt-6.2-sol', 1)
  assert.equal(gpt.maxImageBytes, ref.bytes)
  assert.ok(Math.ceil(gpt.width / 32) * Math.ceil(gpt.height / 32) <= 30_000)
  assert.ok(gpt.width > 4096)
  const group = await target('group/gpt-ds-eco', 1)
  assert.deepEqual([group.width, group.height, group.maxImageBytes], [ref.width, ref.height, ref.bytes])
  await assert.rejects(target('deepseek/deepseek-flash', 601), /600 images/)
})

test('image-aware conversion emits handle text plus image bytes', async () => {
  const context = await toPiContextWithImages(options({ messages: [imageMessage()] }), fakeAttachments)
  assert.equal(context.messages.length, 1)
  const user = context.messages[0] as { role: string; content: unknown }
  assert.equal(user.role, 'user')
  const blocks = user.content as Array<{ type: string; text?: string; data?: string; mimeType?: string }>
  assert.equal(blocks[0]?.type, 'text')
  assert.equal(blocks[0]?.text, 'what is this?')
  assert.equal(blocks[1]?.type, 'text')
  assert.match(blocks[1]?.text ?? '', /shot\.png/)
  assert.equal(blocks[2]?.type, 'image')
  assert.equal(blocks[2]?.mimeType, 'image/png')
  assert.ok((blocks[2]?.data?.length ?? 0) > 0)
})

test('offloaded images degrade to placeholder text', async () => {
  const context = await toPiContextWithImages(
    options({
      messages: [
        { role: 'user', content: [{ type: 'image', attachment: { attachmentId: 'x', mediaType: 'image/png', bytes: 1, width: 10, height: 10 }, offloaded: true }] },
      ],
    }),
    fakeAttachments,
  )
  const user = context.messages[0] as { content: unknown }
  assert.deepEqual(user.content, '[image omitted (offloaded); attachment x]')
})

test('tools pass through and empty tool lists are omitted', () => {
  const withTools = toPiContext(options({ tools: [{ name: 'shell', description: 'run', parameters: { type: 'object' } }] }))
  assert.deepEqual(withTools.tools, [{ name: 'shell', description: 'run', parameters: { type: 'object' } }])
  const withoutTools = toPiContext(options())
  assert.equal(withoutTools.tools, undefined)
})

test('developer messages are skipped (tool updates ride options.tools)', async () => {
  const context = toPiContext(
    options({
      messages: [
        { role: 'user', content: [{ type: 'text', text: 'hi' }] },
        { role: 'developer', content: [{ type: 'tool-addition', toolName: 'x' }] },
      ],
    }),
  )
  assert.equal(context.messages.length, 1)
})
