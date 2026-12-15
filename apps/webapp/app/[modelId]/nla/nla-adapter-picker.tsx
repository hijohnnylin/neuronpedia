'use client';

import { NlaAdapter } from '@/lib/nla-adapters';
import * as DropdownMenu from '@radix-ui/react-dropdown-menu';
import { Check, ChevronDown } from 'lucide-react';

type Props = {
  adapters: NlaAdapter[];
  value: string;
  onChange: (adapter: string) => void;
  disabled: boolean;
};

/**
 * Picks a fine-tune (LoRA) of the source model to read activations from. Shown only for a source
 * that has adapters, at the top of the chat box. Changing it starts a new chat, since the replies
 * and explanations differ.
 */
export default function NLAAdapterPicker({ adapters, value, onChange, disabled }: Props) {
  if (adapters.length === 0) {
    return null;
  }
  const selected = adapters.find((a) => a.id === value);
  const items = [{ id: '', label: 'Base Model' }, ...adapters];

  return (
    <div className="flex min-w-0 items-center gap-x-2 px-1.5 pb-1 pt-1">
      <DropdownMenu.Root modal={false}>
        <DropdownMenu.Trigger asChild disabled={disabled}>
          <button
            type="button"
            aria-label="Fine-Tune"
            title={selected ? `${selected.repo}: ${selected.description}` : 'Base model, no fine-tune'}
            className={`flex h-5 w-[96px] shrink-0 items-center justify-between gap-x-1 rounded-md pl-2 pr-1.5 text-[10px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
              selected
                ? 'bg-sky-700 text-white hover:bg-sky-800'
                : 'bg-slate-100 text-slate-700 hover:bg-slate-200 data-[state=open]:bg-slate-200'
            }`}
          >
            <span className="truncate">{selected ? selected.label : 'Base Model'}</span>
            <ChevronDown className="h-3 w-3 shrink-0" />
          </button>
        </DropdownMenu.Trigger>
        <DropdownMenu.Portal>
          <DropdownMenu.Content
            align="start"
            sideOffset={4}
            className="z-50 max-h-[240px] min-w-[150px] overflow-y-auto rounded-md border border-slate-200 bg-white p-1 shadow-lg"
          >
            <DropdownMenu.RadioGroup value={value} onValueChange={onChange}>
              {items.map((a) => (
                <DropdownMenu.RadioItem
                  key={a.id}
                  value={a.id}
                  className="relative flex cursor-pointer select-none items-center rounded py-1 pl-6 pr-2 text-[11px] text-slate-700 outline-none data-[highlighted]:bg-sky-50 data-[state=checked]:font-semibold data-[highlighted]:text-sky-700"
                >
                  <DropdownMenu.ItemIndicator className="absolute left-1.5 flex items-center">
                    <Check className="h-3 w-3" />
                  </DropdownMenu.ItemIndicator>
                  {a.label}
                </DropdownMenu.RadioItem>
              ))}
            </DropdownMenu.RadioGroup>
          </DropdownMenu.Content>
        </DropdownMenu.Portal>
      </DropdownMenu.Root>
      {selected && (
        <div className="flex min-w-0 flex-col gap-y-0.5">
          <div className="text-[7px] font-medium uppercase leading-none text-slate-400">Fine-Tune</div>
          <a
            href={`https://huggingface.co/${selected.repo}`}
            target="_blank"
            rel="noreferrer"
            title={selected.description}
            className="min-w-0 truncate text-[9px] leading-none text-slate-600 hover:text-slate-800 hover:underline"
          >
            {selected.repo}
          </a>
        </div>
      )}
    </div>
  );
}
