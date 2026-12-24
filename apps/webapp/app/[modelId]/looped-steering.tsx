import { Card, CardContent } from '@/components/shadcn/card';
import { INKLING_STEER_PRESETS } from '@/lib/utils/inkling-steer-presets';
import { INKLING_MODEL_ID } from '@/lib/utils/looped-transformers';
import { ArrowRight, MessageSquare } from 'lucide-react';
import Link from 'next/link';
import LoopedPanelHeader from './looped-panel-header';
import { EmojiName } from './looped-workspace-lenses';

export default function LoopedSteering() {
  return (
    <Card className="w-full bg-white">
      <LoopedPanelHeader title="Steering" docsUrl="https://docs.neuronpedia.org/steering" />
      <CardContent className="pb-8 text-sm leading-relaxed text-slate-600">
        <div className="grid grid-cols-1 gap-3 text-xs lg:grid-cols-4 lg:items-center">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:col-span-3 lg:grid-cols-3">
            {INKLING_STEER_PRESETS.map((preset) => (
              <Link
                key={preset.alias}
                // Opens a saved chat, with the preset's neuron and strength selected.
                href={`/${INKLING_MODEL_ID}/steer?saved=${preset.exampleSteerOutputId}`}
                prefetch={false}
                className="group flex h-12 flex-row items-center justify-between gap-x-2 rounded-lg border border-slate-200 pl-5 pr-3 font-medium text-slate-700 hover:border-sky-600 hover:text-sky-700"
              >
                <EmojiName name={preset.name} />
                <ArrowRight className="h-3.5 w-3.5 shrink-0 text-slate-300 group-hover:text-sky-700" aria-hidden />
              </Link>
            ))}
          </div>
          {/* Without a preset the steer page opens with nothing selected. */}
          <Link
            href={`/${INKLING_MODEL_ID}/steer`}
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
