import { ModelWithPartialRelations } from '@/prisma/generated/zod';
import { describe, expect, it } from 'vitest';
import { getBrowseStartForModel } from './source';

type Vis = 'PUBLIC' | 'UNLISTED' | 'PRIVATE';

function sourceSet(name: string, sourceIds: string[], visibility: Vis) {
  return {
    name,
    visibility,
    hasDashboards: true,
    sources: sourceIds.map((id) => ({ id, hasDashboards: true, visibility })),
  };
}

function start(visibility: Vis, sourceSets: ReturnType<typeof sourceSet>[], startSourceId?: string) {
  const model = { id: 'm', visibility, sourceSets } as unknown as ModelWithPartialRelations;
  const { sourceSet: set, source } = getBrowseStartForModel(model, startSourceId);
  return [set?.name, source?.id];
}

const UNLISTED_NEURONS = sourceSet('neurons', ['0', '24'], 'UNLISTED');
const PRIVATE_SET = sourceSet('a-private', ['0-a-private'], 'PRIVATE');
const PUBLIC_SET = sourceSet('res', ['0-res', '1-res'], 'PUBLIC');

describe('getBrowseStartForModel', () => {
  it("opens an unlisted model's unlisted set on the given layer, else on its first", () => {
    expect(start('UNLISTED', [UNLISTED_NEURONS], '24')).toEqual(['neurons', '24']);
    expect(start('UNLISTED', [UNLISTED_NEURONS])).toEqual(['neurons', '0']);
    expect(start('UNLISTED', [UNLISTED_NEURONS], '99')).toEqual(['neurons', '0']);
  });

  it('prefers neurons over another unlisted set that comes first by name', () => {
    const sae = sourceSet('mlpin', ['24-mlpin', '36-mlpin'], 'UNLISTED');
    expect(start('UNLISTED', [sae, UNLISTED_NEURONS], '24')).toEqual(['neurons', '24']);
    expect(start('UNLISTED', [sae], '24')).toEqual(['mlpin', '24-mlpin']);
  });

  it('never opens a public model on an unlisted or private set', () => {
    expect(start('PUBLIC', [UNLISTED_NEURONS, PRIVATE_SET], '24')).toEqual([undefined, undefined]);
    expect(start('PUBLIC', [UNLISTED_NEURONS, PUBLIC_SET])).toEqual(['res', '0-res']);
  });

  it('never opens a private set, and prefers a public set on an unlisted model', () => {
    expect(start('UNLISTED', [PRIVATE_SET])).toEqual([undefined, undefined]);
    expect(start('UNLISTED', [UNLISTED_NEURONS, PUBLIC_SET])).toEqual(['res', '0-res']);
  });
});
