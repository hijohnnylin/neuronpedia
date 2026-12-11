import { badRequest } from '@/lib/api-error';
import { getModelByIdWithSourceSets } from '@/lib/db/model';
import { RequestOptionalUser, withOptionalUser } from '@/lib/with-user';
import { NextResponse } from 'next/server';
import { object, string } from 'yup';

const GetModelRequestSchema = object({
  id: string().required(),
});

export const POST = withOptionalUser(async (request: RequestOptionalUser) => {
  const body = await request.json().catch(() => {
    throw badRequest('Request body must be JSON.');
  });
  // A failed validation surfaces as a 400 through the wrapper, rather than reaching prisma with an
  // undefined id and coming back as a 500.
  const { id } = await GetModelRequestSchema.validate(body);
  const model = await getModelByIdWithSourceSets(id, request.user);
  return NextResponse.json(model);
});
