import { prisma } from '@/lib/db';
import { UserSecretType } from '@prisma/client';
import { ANTHROPIC_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY, OPENROUTER_API_KEY } from '../env';
import { AuthenticatedUser } from '../with-user';
import { getUserByName } from './user';

export const getUserSecret = async (username: string, type: UserSecretType) =>
  prisma.userSecret.findUnique({
    where: {
      username_type: {
        username,
        type,
      },
    },
  });

export const updateUserSecret = async (username: string, type: UserSecretType, value: string) =>
  prisma.userSecret.upsert({
    where: {
      username_type: {
        username,
        type,
      },
    },
    update: {
      value,
    },
    create: {
      username,
      type,
      value,
    },
  });

export const removeUserSecret = async (username: string, type: UserSecretType) => {
  if (type === UserSecretType.NEURONPEDIA) {
    throw new Error('Cannot remove neuronpedia secret');
  }
  // deleteMany rather than delete: clearing a key that is already gone (never set, removed in another tab, or a
  // double submit) should be a no-op, not a P2025 "Record to delete does not exist" 500.
  return prisma.userSecret.deleteMany({
    where: {
      username,
      type,
    },
  });
};

export const getAutoInterpKeyToUse = async (type: UserSecretType, user: AuthenticatedUser) => {
  // get user, if it's admin, use the stored secret
  const authedUser = await getUserByName(user.name);
  if (authedUser.canTriggerExplanations) {
    if (type === UserSecretType.OPENAI) {
      return OPENAI_API_KEY;
    }
    if (type === UserSecretType.GOOGLE) {
      return GEMINI_API_KEY;
    }
    if (type === UserSecretType.ANTHROPIC) {
      return ANTHROPIC_API_KEY;
    }
    return OPENROUTER_API_KEY;
  }
  const secret = await getUserSecret(user.name, type);
  return secret?.value;
};
