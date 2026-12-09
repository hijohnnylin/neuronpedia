import { toErrorResponse } from '@/lib/api-error';
import { tokenizeText } from '@/lib/utils/inference';
import { NextRequest, NextResponse } from 'next/server';
import * as yup from 'yup';

const MAX_TOKENIZE_CHARS = 10000;

const tokenizeRequestSchema = yup.object({
  prompt: yup.string().max(MAX_TOKENIZE_CHARS).min(1).required(),
  modelId: yup.string().min(1).required(),
  prependBos: yup.boolean().default(true),
});

export async function POST(request: NextRequest) {
  try {
    let body;
    try {
      body = await request.json();
    } catch (error) {
      return NextResponse.json({ error: 'Invalid JSON body' }, { status: 400 });
    }

    const validatedData = await tokenizeRequestSchema.validate(body);

    const tokenized = await tokenizeText(validatedData.modelId, validatedData.prompt, validatedData.prependBos);

    // Same shape the raw openapi-fetch result serialized to, so existing readers of `data` keep working.
    return NextResponse.json({ data: tokenized, response: {} }, { status: 200 });
  } catch (error) {
    if (error instanceof yup.ValidationError) {
      return NextResponse.json({ error: 'Validation error', details: error.errors }, { status: 400 });
    }
    // Inference's own 4xx/503 pass through with their message; anything else is an opaque,
    // reported 500. Raw exception text is no longer sent to the client.
    return toErrorResponse(error, request);
  }
}
