'use client';

import { Card, CardContent, CardHeader, CardTitle } from '@/components/shadcn/card';
import { INKLING_MODEL_ID } from '@/lib/utils/looped-transformers';
import { ArrowUpRight, Check, Copy } from 'lucide-react';
import { useState } from 'react';

const BUCKET_URL = 'https://neuronpedia-datasets.s3.us-east-1.amazonaws.com';
const EXPORTS_PREFIX = `v1/${INKLING_MODEL_ID}/`;
// Agents get this URL too: the page's list is built with JavaScript, so index.html in the bucket also carries a note on
// listing the files without it.
const BROWSE_URL = `${BUCKET_URL}/index.html?prefix=${EXPORTS_PREFIX}`;

export default function LoopedDataExports() {
  const [copied, setCopied] = useState(false);

  const copyBrowseUrl = async () => {
    try {
      await navigator.clipboard.writeText(BROWSE_URL);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (error) {
      console.error('Could not copy the exports URL:', error);
    }
  };

  return (
    <Card className="w-full bg-white">
      <CardHeader className="w-full pb-5">
        <CardTitle>Data Exports</CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-x-6 gap-y-5 pb-8 text-xs text-slate-600 lg:flex-row">
        <a
          href={BROWSE_URL}
          target="_blank"
          rel="noopener noreferrer"
          className="flex min-h-16 shrink-0 flex-col items-center justify-center gap-y-1 rounded-lg bg-sky-700 px-5 py-3 text-center text-white hover:bg-sky-800"
        >
          <span className="flex flex-row items-center gap-x-1.5 font-medium">
            Browse on S3
            <ArrowUpRight className="h-3.5 w-3.5" aria-hidden />
          </span>
          <span className="break-all font-mono text-[11px] text-sky-100">neuronpedia-datasets/{EXPORTS_PREFIX}</span>
        </a>
        <div className="flex min-w-0 flex-1 flex-col gap-y-2">
          <p>Using an agent? Point it to this URL to find and download the files:</p>
          <div className="flex flex-row items-center gap-x-3 rounded-lg bg-slate-100 py-2 pl-3 pr-2">
            <code className="min-w-0 flex-1 break-all font-mono text-slate-700">{BROWSE_URL}</code>
            <button
              type="button"
              onClick={copyBrowseUrl}
              className="flex h-8 shrink-0 flex-row items-center gap-x-1.5 rounded-md border border-slate-200 bg-white px-2.5 font-medium text-slate-600 hover:border-sky-600 hover:text-sky-700"
            >
              {copied ? <Check className="h-3.5 w-3.5" aria-hidden /> : <Copy className="h-3.5 w-3.5" aria-hidden />}
              <span aria-live="polite">{copied ? 'Copied' : 'Copy'}</span>
            </button>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
