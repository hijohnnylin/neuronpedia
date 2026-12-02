import { notFound } from '@/lib/api-error';
import { getExplanationByIdWithDetails } from '@/lib/db/explanation';
import { RequestOptionalUser, withOptionalUser } from '@/lib/with-user';
import { Prisma } from '@prisma/client';
import { NextResponse } from 'next/server';

export const GET = withOptionalUser(
  async (
    request: RequestOptionalUser,
    {
      params,
    }: {
      params: { explanationId: string };
    },
  ) => {
    const explanation = await getExplanationByIdWithDetails(params.explanationId, request.user).catch(
      (error: unknown) => {
        if (error instanceof Prisma.NotFoundError) {
          throw notFound('Explanation not found');
        }
        throw error;
      },
    );
    return NextResponse.json(explanation);
  },
);
