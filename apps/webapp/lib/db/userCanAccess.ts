import { prisma } from '@/lib/db';
import { getSourceSetNameFromSource } from '@/lib/utils/source';
import { AuthenticatedUser } from '@/lib/with-user';
import { Visibility } from '@prisma/client';
import { cache } from 'react';
import { notFound } from '../api-error';
import { NEXT_PUBLIC_URL } from '../env';

export const ERROR_NOT_FOUND_MESSAGE = `The model, source, or feature you specified is not available. Check available public models/sources (including which ones have inference enabled) at ${NEXT_PUBLIC_URL}/available-resources`;

// Unlisted models and source sets are link-accessible by product design: hidden from
// directories, openable by anyone holding the URL. Read paths therefore usually mean
// EVERYONE; CREATOR_AND_ALLOWED_USERS is the strict mode (creator only). The clause's
// default is strict — callers that mean link-accessible pass EVERYONE explicitly.
export enum AllowUnlistedFor {
  EVERYONE,
  CREATOR_AND_ALLOWED_USERS,
}

// Maps the allowUnlisted flag to the clause mode: true = unlisted content is
// link-accessible (anyone with the URL), false = strict (creator only).
const allowUnlistedMode = (allowUnlisted: boolean): AllowUnlistedFor =>
  allowUnlisted ? AllowUnlistedFor.EVERYONE : AllowUnlistedFor.CREATOR_AND_ALLOWED_USERS;

export function userCanAccessClause(
  user?: AuthenticatedUser | null,
  allowUnlisted: AllowUnlistedFor = AllowUnlistedFor.CREATOR_AND_ALLOWED_USERS,
) {
  const toReturn = {
    OR: [
      // users in general can only see PUBLIC models
      ...[{ visibility: Visibility.PUBLIC }],
      // set returning unlisted behavior based on allowUnlisted
      ...(allowUnlisted === AllowUnlistedFor.EVERYONE
        ? [{ visibility: Visibility.UNLISTED }]
        : // DO NOT REMOVE USER CHECK HERE - otherwise creatorId and allowedUsers will just allow everyone
          allowUnlisted === AllowUnlistedFor.CREATOR_AND_ALLOWED_USERS && user
          ? [
              {
                AND: [
                  {
                    visibility: Visibility.UNLISTED,
                    OR: [{ creatorId: user?.id }],
                  },
                ],
              },
            ]
          : []),
      // if it's UNLISTED or PRIVATE
      // creator of model can access (an allowedUsers column does not exist yet)
      ...(user ? [{ creatorId: user.id }] : []),
    ],
  };
  // debug log
  // if (allowUnlisted === AllowUnlistedFor.CREATOR_AND_ALLOWED_USERS) {
  //   console.log(JSON.stringify(toReturn, null, 2));
  // }
  return toReturn;
}

export const userCanAccessRelease = async (releaseName: string, user: AuthenticatedUser | null = null) => {
  // user is admin
  if (user) {
    const userDb = await prisma.user.findUnique({
      where: {
        id: user?.id,
      },
      select: {
        admin: true,
      },
    });
    if (userDb?.admin) {
      return true;
    }
  }
  // user can access release
  const release = await prisma.sourceRelease.findUnique({
    where: {
      name: releaseName,
      ...userCanAccessClause(user, AllowUnlistedFor.EVERYONE),
    },
  });
  if (!release) {
    return false;
  }
  return true;
};

export const userCanAccessModel = async (
  modelId: string,
  user: AuthenticatedUser | null = null,
  // true: unlisted content is link-accessible (anyone with the URL can open it).
  // false: strict — unlisted content is readable only by its creator.
  allowUnlisted = false,
) => {
  // user is admin
  if (user) {
    const userDb = await prisma.user.findUnique({
      where: {
        id: user?.id,
      },
      select: {
        admin: true,
      },
    });
    if (userDb?.admin) {
      return true;
    }
  }
  // user can access model
  const model = await prisma.model.findUnique({
    where: {
      id: modelId,
      ...userCanAccessClause(user, allowUnlistedMode(allowUnlisted)),
    },
  });
  if (!model) {
    return false;
  }
  return true;
};

const queryUserCanAccessModelAndSourceSet = async (
  modelId: string,
  sourceSetName: string,
  userId: string | null,
  allowUnlisted: boolean,
) => {
  // The access checks read only the user id.
  const user: AuthenticatedUser | null = userId ? { id: userId, name: '' } : null;
  // user is admin
  if (user) {
    const userDb = await prisma.user.findUnique({
      where: {
        id: user.id,
      },
      select: {
        admin: true,
      },
    });
    if (userDb?.admin) {
      return true;
    }
  }
  // user can access model
  const model = await prisma.model.findUnique({
    where: {
      id: modelId,
      ...userCanAccessClause(user, allowUnlistedMode(allowUnlisted)),
    },
    select: { id: true },
  });
  if (!model) {
    return false;
  }
  // can access layer / sourceSet
  // look up the sourceSet
  const sourceSet = await prisma.sourceSet.findUnique({
    where: {
      modelId_name: {
        modelId,
        name: sourceSetName,
      },
      ...userCanAccessClause(user, allowUnlistedMode(allowUnlisted)),
    },
    select: { modelId: true },
  });
  if (!sourceSet) {
    return false;
  }
  return true;
};

// Cached per request, so a page and its metadata share the queries.
const userCanAccessModelAndSourceSetCached = cache(queryUserCanAccessModelAndSourceSet);

export const userCanAccessModelAndSourceSet = async (
  modelId: string,
  sourceSetName: string,
  user: AuthenticatedUser | null = null,
  // true: unlisted content is link-accessible (anyone with the URL can open it).
  // false: strict — unlisted content is readable only by its creator.
  allowUnlisted = false,
) => userCanAccessModelAndSourceSetCached(modelId, sourceSetName, user?.id ?? null, allowUnlisted);

// Which of these model + source set pairs the user can access. Takes at most two queries however many
// pairs are passed. Same rules as userCanAccessModelAndSourceSet: unlisted ones open for everyone.
export const filterAccessibleSourceSets = async (
  pairs: { modelId: string; name: string }[],
  user: AuthenticatedUser | null = null,
) => {
  if (pairs.length === 0) {
    return [];
  }
  if (user) {
    const userDb = await prisma.user.findUnique({ where: { id: user.id }, select: { admin: true } });
    if (userDb?.admin) {
      return pairs;
    }
  }
  const accessClause = userCanAccessClause(user, AllowUnlistedFor.EVERYONE);
  return prisma.sourceSet.findMany({
    where: {
      AND: [{ OR: pairs.map(({ modelId, name }) => ({ modelId, name })) }, accessClause],
      model: accessClause,
    },
    select: { modelId: true, name: true },
  });
};

export const assertUserCanAccessRelease = async (releaseName: string, user: AuthenticatedUser | null = null) => {
  const permitted = await userCanAccessRelease(releaseName, user);
  if (!permitted) {
    throw notFound(ERROR_NOT_FOUND_MESSAGE);
  }
  return true;
};

export const assertUserCanAccessModelAndSource = async (
  modelId: string,
  layer: string,
  user: AuthenticatedUser | null = null,
) => {
  const permitted = await userCanAccessModelAndSourceSet(modelId, getSourceSetNameFromSource(layer), user, true);
  if (!permitted) {
    throw notFound(ERROR_NOT_FOUND_MESSAGE);
  }
  return true;
};

export const assertUserCanAccessModel = async (modelId: string, user: AuthenticatedUser | null = null) => {
  const permitted = await userCanAccessModel(modelId, user, true);
  if (!permitted) {
    throw notFound(ERROR_NOT_FOUND_MESSAGE);
  }
  return true;
};

export const assertUserCanAccessModelAndSourceSet = async (
  modelId: string,
  sourceSet: string,
  user: AuthenticatedUser | null = null,
) => {
  const permitted = await userCanAccessModelAndSourceSet(modelId, sourceSet, user, true);
  if (!permitted) {
    throw notFound(ERROR_NOT_FOUND_MESSAGE);
  }
  return true;
};

// ========== MARK: Write access to model/sourceSet (for creating/uploading features)

export const userCanWriteModelAndSourceSet = async (
  modelId: string,
  sourceSetName: string,
  user: AuthenticatedUser,
) => {
  // user is admin
  if (user) {
    const userDb = await prisma.user.findUnique({
      where: {
        id: user?.id,
      },
      select: {
        admin: true,
      },
    });
    if (userDb?.admin) {
      return true;
    }
  }
  // user can write model - only creator can do this
  const model = await prisma.model.findUnique({
    where: {
      id: modelId,
      creatorId: user.id,
    },
  });
  if (!model) {
    return false;
  }
  // user can write source/sourceSet - only creator can
  const sourceSet = await prisma.sourceSet.findUnique({
    where: {
      modelId_name: {
        modelId,
        name: sourceSetName,
      },
      creatorId: user.id,
    },
  });
  if (!sourceSet) {
    return false;
  }
  return true;
};

export const assertUserCanWriteModelAndSource = async (modelId: string, layer: string, user: AuthenticatedUser) => {
  const permitted = await userCanWriteModelAndSourceSet(modelId, getSourceSetNameFromSource(layer), user);
  if (!permitted) {
    throw notFound(ERROR_NOT_FOUND_MESSAGE);
  }
  return true;
};
