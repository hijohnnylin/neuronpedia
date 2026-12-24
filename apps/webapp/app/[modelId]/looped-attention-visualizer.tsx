'use client';

import type { ModelHeadMetricsRow } from '@/components/panes/model-head-metrics-pane';
import { useGlobalContext } from '@/components/provider/global-provider';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/shadcn/card';
import { LoadingSquare } from '@/components/svg/loading-square';
import { INKLING_MODEL_ID } from '@/lib/utils/looped-transformers';
import dynamic from 'next/dynamic';
import { ReactNode, useEffect, useRef, useState } from 'react';

function Placeholder({ children }: { children: ReactNode }) {
  return (
    <Card className="flex min-h-[inherit] w-full flex-col bg-white">
      <CardHeader className="pb-3">
        <CardTitle>Attention Visualizer</CardTitle>
      </CardHeader>
      <CardContent className="flex flex-1 items-center justify-center text-sm text-slate-500">{children}</CardContent>
    </Card>
  );
}

const ModelHeadMetricsPane = dynamic(() => import('@/components/panes/model-head-metrics-pane'), {
  ssr: false,
  loading: () => (
    <Placeholder>
      <LoadingSquare />
    </Placeholder>
  ),
});

// The model page's Attention Visualizer. Its code and head metrics load only once the panel is near the screen.
export default function LoopedAttentionVisualizer() {
  const { getInferenceEnabledForModel } = useGlobalContext();
  const ref = useRef<HTMLDivElement>(null);
  const [isNear, setIsNear] = useState(false);
  const [metrics, setMetrics] = useState<ModelHeadMetricsRow[] | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (!ref.current) return undefined;
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          setIsNear(true);
          observer.disconnect();
        }
      },
      { rootMargin: '400px 0px' },
    );
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!isNear) return undefined;
    const controller = new AbortController();
    fetch('/api/model/head-metrics/list', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ modelId: INKLING_MODEL_ID }),
      signal: controller.signal,
    })
      .then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.json();
      })
      .then(setMetrics)
      .catch((error) => {
        if (controller.signal.aborted) return;
        console.error('Error loading head metrics:', error);
        setFailed(true);
      });
    return () => controller.abort();
  }, [isNear]);

  return (
    // The minimum height is close to the panel's with no head selected, so the panels below barely move when it loads.
    <div ref={ref} className="min-h-[584px] w-full sm:min-h-[326px]">
      {metrics ? (
        <ModelHeadMetricsPane
          modelId={INKLING_MODEL_ID}
          metrics={metrics}
          inferenceEnabled={getInferenceEnabledForModel(INKLING_MODEL_ID)}
        />
      ) : (
        <Placeholder>
          {failed ? 'Could not load the attention heads. Reload the page to retry.' : <LoadingSquare />}
        </Placeholder>
      )}
    </div>
  );
}
