import { SourceReleaseWithPartialRelations } from '@/prisma/generated/zod';
import { describe, expect, it } from 'vitest';
import { getDefaultSourceSetAndSourceForRelease, isListedForModel } from './source';

describe('isListedForModel', () => {
  it('lists public sets everywhere', () => {
    expect(isListedForModel('PUBLIC', 'PUBLIC')).toBe(true);
    expect(isListedForModel('PUBLIC', 'UNLISTED')).toBe(true);
  });

  it("lists an unlisted model's own unlisted sets, and a public model's unlisted ones nowhere", () => {
    expect(isListedForModel('UNLISTED', 'UNLISTED')).toBe(true);
    expect(isListedForModel('UNLISTED', 'PUBLIC')).toBe(false);
    expect(isListedForModel('UNLISTED', undefined)).toBe(false);
  });

  it('never lists a private set', () => {
    expect(isListedForModel('PRIVATE', 'UNLISTED')).toBe(false);
    expect(isListedForModel('PRIVATE', 'PRIVATE')).toBe(false);
  });
});

describe('getDefaultSourceSetAndSourceForRelease', () => {
  it('renders a release whose sets the user cannot see instead of throwing', () => {
    const release = { name: 'looped-transformers', defaultSourceSetName: 'neurons', sourceSets: [] };
    expect(getDefaultSourceSetAndSourceForRelease(release as unknown as SourceReleaseWithPartialRelations)).toEqual({
      defaultSourceSet: undefined,
      defaultSource: undefined,
    });
  });
});
