'use client';

import { Card, CardContent } from '@/components/shadcn/card';
import { INKLING_MODEL_ID } from '@/lib/utils/looped-transformers';
import { ArrowRight, MessageSquare } from 'lucide-react';
import Link from 'next/link';
import { JLENS_MODEL_TOGGLE_OPTIONS } from './jlens/jlens-model-selector';
import LoopedPanelHeader from './looped-panel-header';

const DEMOS = JLENS_MODEL_TOGGLE_OPTIONS.find((option) => option.modelId === INKLING_MODEL_ID)?.demos ?? [];

// For a name that starts with an emoji. This puts more than a plain space after it.
export function EmojiName({ name }: { name: string }) {
  const [emoji, ...words] = name.split(' ');
  return (
    <span>
      <span className="mr-2.5">{emoji}</span>
      {words.join(' ')}
    </span>
  );
}

export default function LoopedWorkspaceLenses() {
  return (
    <Card className="w-full bg-white">
      <LoopedPanelHeader title="Workspace Lenses" docsUrl="https://docs.neuronpedia.org/jacobian-lens" />
      <CardContent className="pb-8 text-sm leading-relaxed text-slate-600">
        <div className="grid grid-cols-1 gap-3 text-xs lg:grid-cols-4 lg:items-center">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:col-span-3 lg:grid-cols-3">
            {DEMOS.map((demo) => (
              <Link
                key={demo.shareId}
                href={`/${INKLING_MODEL_ID}/jlens?shareId=${demo.shareId}`}
                prefetch={false}
                className="group flex h-12 flex-row items-center justify-between gap-x-2 rounded-lg border border-slate-200 pl-5 pr-3 font-medium text-slate-700 hover:border-sky-600 hover:text-sky-700"
              >
                <EmojiName name={demo.displayName} />
                <ArrowRight className="h-3.5 w-3.5 shrink-0 text-slate-300 group-hover:text-sky-700" aria-hidden />
              </Link>
            ))}
          </div>
          {/* Without a shareId the lens page opens in free chat. */}
          <Link
            href={`/${INKLING_MODEL_ID}/jlens`}
            prefetch={false}
            className="flex h-12 flex-row items-center justify-center gap-x-2 rounded-lg bg-sky-700 px-3 font-medium text-white hover:bg-sky-800"
          >
            <MessageSquare className="h-4 w-4" aria-hidden />
            Free Chat
          </Link>
        </div>
      </CardContent>
    </Card>
  );
}
