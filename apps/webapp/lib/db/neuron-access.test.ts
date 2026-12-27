import { beforeEach, describe, expect, it, vi } from 'vitest';
import { NeuronIdentifier } from '../utils/neuron-identifier';
import { filterToUserCanAccessNeurons, getNeurons } from './neuron';

const { userFindUnique, sourceSetFindMany, neuronFindMany } = vi.hoisted(() => ({
  userFindUnique: vi.fn(),
  sourceSetFindMany: vi.fn(),
  neuronFindMany: vi.fn(),
}));
vi.mock('@/lib/db', () => ({
  prisma: {
    user: { findUnique: userFindUnique },
    sourceSet: { findMany: sourceSetFindMany },
    neuron: { findMany: neuronFindMany },
  },
}));

type Row = Record<string, any>;

// Evaluates the parts of a prisma `where` that the access check uses.
function matches(row: Row, where: Row): boolean {
  return Object.entries(where).every(([key, value]) => {
    if (key === 'OR') return value.some((clause: Row) => matches(row, clause));
    if (key === 'AND') return value.every((clause: Row) => matches(row, clause));
    return value !== null && typeof value === 'object' ? matches(row[key], value) : row[key] === value;
  });
}

const row = (modelId: string, modelVisibility: string, name: string, visibility: string) => ({
  modelId,
  name,
  visibility,
  creatorId: 'owner',
  model: { visibility: modelVisibility, creatorId: 'owner' },
});
const ROWS = [
  row('public', 'PUBLIC', 'res', 'PUBLIC'),
  row('public', 'PUBLIC', 'secret', 'PRIVATE'),
  row('public', 'PUBLIC', 'neurons', 'PUBLIC'),
  row('unlisted', 'UNLISTED', 'res', 'UNLISTED'),
  row('private', 'PRIVATE', 'res', 'PUBLIC'),
];
const FEATURES = [
  new NeuronIdentifier('public', '0-res', '1'),
  new NeuronIdentifier('public', '0-secret', '1'),
  new NeuronIdentifier('public', '0', '1'),
  new NeuronIdentifier('unlisted', '0-res', '1'),
  new NeuronIdentifier('private', '0-res', '1'),
];
const OPEN_TO_ALL = [FEATURES[0], FEATURES[2], FEATURES[3]];

beforeEach(() => {
  vi.clearAllMocks();
  userFindUnique.mockImplementation(async ({ where }: Row) => ({ admin: where.id === 'admin' }));
  sourceSetFindMany.mockImplementation(async ({ where }: Row) => ROWS.filter((r) => matches(r, where)));
  neuronFindMany.mockResolvedValue([]);
});

describe('filterToUserCanAccessNeurons', () => {
  it('keeps public and unlisted features and drops private ones for an anonymous caller', async () => {
    expect(await filterToUserCanAccessNeurons(FEATURES, null)).toEqual(OPEN_TO_ALL);
  });

  it('gives another signed-in user the same as an anonymous caller', async () => {
    expect(await filterToUserCanAccessNeurons(FEATURES, { id: 'other', name: '' })).toEqual(OPEN_TO_ALL);
  });

  it('gives the creator and admins everything', async () => {
    expect(await filterToUserCanAccessNeurons(FEATURES, { id: 'owner', name: '' })).toEqual(FEATURES);
    expect(await filterToUserCanAccessNeurons(FEATURES, { id: 'admin', name: '' })).toEqual(FEATURES);
  });

  it('checks each source set once, in one query, however many features there are', async () => {
    const many = Array.from({ length: 3000 }, (_, i) => new NeuronIdentifier('public', `${i % 26}-res`, String(i)));
    expect(await filterToUserCanAccessNeurons(many, null)).toHaveLength(3000);
    expect(sourceSetFindMany).toHaveBeenCalledOnce();
    expect(sourceSetFindMany.mock.calls[0][0].where.AND[0].OR).toEqual([{ modelId: 'public', name: 'res' }]);
  });
});

describe('getNeurons', () => {
  it('only queries the features the caller can access', async () => {
    await getNeurons(FEATURES, null);
    expect(neuronFindMany.mock.calls[0][0].where.OR).toEqual(OPEN_TO_ALL);
  });
});
