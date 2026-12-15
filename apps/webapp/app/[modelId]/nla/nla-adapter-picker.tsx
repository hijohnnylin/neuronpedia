'use client';

import { NlaAdapter } from '@/lib/nla-adapters';

type Props = {
  adapters: NlaAdapter[];
  value: string;
  onChange: (adapter: string) => void;
  disabled: boolean;
};

/**
 * Picks a fine-tune (LoRA) of the source model to read activations from. Shown only for a source
 * that has adapters. Changing it starts a new chat, since the replies and explanations differ.
 */
export default function NLAAdapterPicker({ adapters, value, onChange, disabled }: Props) {
  if (adapters.length === 0) {
    return null;
  }
  const selected = adapters.find((a) => a.id === value);
  return (
    <div className="mt-2 flex w-full min-w-0 flex-wrap items-center gap-x-2 gap-y-1 px-2.5">
      <label htmlFor="nla-adapter" className="text-[10px] font-medium uppercase text-slate-500">
        Fine-tune
      </label>
      <select
        id="nla-adapter"
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(e.target.value)}
        className="h-7 min-w-0 max-w-full rounded-md border border-slate-200 bg-white px-2 py-0 text-[11px] text-slate-700 disabled:cursor-not-allowed disabled:opacity-50"
      >
        <option value="">Base model</option>
        {adapters.map((a) => (
          <option key={a.id} value={a.id}>
            {a.label}
          </option>
        ))}
      </select>
      {selected && (
        <a
          href={`https://huggingface.co/${selected.repo}`}
          target="_blank"
          rel="noreferrer"
          title={selected.description}
          className="min-w-0 truncate text-[10px] text-sky-700 hover:underline"
        >
          {selected.repo}
        </a>
      )}
    </div>
  );
}
