import { Button } from '@/components/shadcn/button';
import { CardHeader, CardTitle } from '@/components/shadcn/card';

// A panel's title with a link to its docs, like the Search via Inference panel's.
export default function LoopedPanelHeader({ title, docsUrl }: { title: string; docsUrl: string }) {
  return (
    <CardHeader className="w-full pb-3.5 pt-5">
      <div className="flex w-full flex-row items-center justify-between">
        <CardTitle>{title}</CardTitle>
        <Button
          asChild
          variant="outline"
          size="sm"
          className="flex flex-row gap-x-2 rounded-full text-sm font-semibold text-slate-400 shadow-sm"
        >
          <a href={docsUrl} target="_blank" rel="noreferrer" aria-label={`${title} docs`}>
            ?
          </a>
        </Button>
      </div>
    </CardHeader>
  );
}
