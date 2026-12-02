'use client';

import { useGlobalContext } from '@/components/provider/global-provider';
import { useGraphModalContext } from '@/components/provider/graph-modal-provider';
import { useGraphContext } from '@/components/provider/graph-provider';
import { Button } from '@/components/shadcn/button';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/shadcn/dialog';
import { Input } from '@/components/shadcn/input';
import { Label } from '@/components/shadcn/label';
import { LoadingSquare } from '@/components/svg/loading-square';
import {
  getEstimatedTimeFromNumTokens,
  GRAPH_DESIREDLOGITPROB_DEFAULT,
  GRAPH_DESIREDLOGITPROB_MAX,
  GRAPH_DESIREDLOGITPROB_MIN,
  GRAPH_EDGETHRESHOLD_DEFAULT,
  GRAPH_EDGETHRESHOLD_DEFAULT_LORSA,
  GRAPH_EDGETHRESHOLD_MAX,
  GRAPH_EDGETHRESHOLD_MAX_LORSA,
  GRAPH_EDGETHRESHOLD_MIN,
  GRAPH_EDGETHRESHOLD_MIN_LORSA,
  GRAPH_GENERATION_ENABLED_MODELS,
  GRAPH_MAX_PROMPT_LENGTH_CHARS,
  GRAPH_MAX_TOKENS,
  GRAPH_MAXFEATURENODES_DEFAULT,
  GRAPH_MAXFEATURENODES_DEFAULT_LORSA,
  GRAPH_MAXFEATURENODES_MAX,
  GRAPH_MAXFEATURENODES_MAX_LORSA,
  GRAPH_MAXFEATURENODES_MIN,
  GRAPH_MAXFEATURENODES_MIN_LORSA,
  GRAPH_MAXNLOGITS_DEFAULT,
  GRAPH_MAXNLOGITS_MAX,
  GRAPH_MAXNLOGITS_MIN,
  GRAPH_NODETHRESHOLD_DEFAULT,
  GRAPH_NODETHRESHOLD_DEFAULT_LORSA,
  GRAPH_NODETHRESHOLD_MAX,
  GRAPH_NODETHRESHOLD_MAX_LORSA,
  GRAPH_NODETHRESHOLD_MIN,
  GRAPH_NODETHRESHOLD_MIN_LORSA,
  GRAPH_QKTOPFRACTION_DEFAULT,
  GRAPH_QKTOPFRACTION_MAX,
  GRAPH_QKTOPFRACTION_MIN,
  GRAPH_QKTOPK_DEFAULT,
  GRAPH_QKTOPK_MAX,
  GRAPH_QKTOPK_MIN,
  GraphChatMessage,
  graphGenerateSchemaClient,
  GraphTokenizeResponse,
  LORSA_MAX_TOKENS,
  LORSA_MODELS,
} from '@/lib/utils/graph';
import * as RadixSelect from '@radix-ui/react-select';
import * as RadixSlider from '@radix-ui/react-slider';
import { Form, Formik, FormikHelpers, FormikProps } from 'formik';
import _ from 'lodash';
import { ChevronDownIcon, ChevronUpIcon, X } from 'lucide-react';
import { useSession } from 'next-auth/react';
import { useCallback, useEffect, useRef, useState } from 'react';
import ReactTextareaAutosize from 'react-textarea-autosize';

import { ChatMessage } from '@/lib/utils/steer';

// Sentinel for the "every graph host was busy" case, which reaches us as a 503
// and gets a friendlier message than a generic failure.
const AT_CAPACITY_ERROR = 'AT_CAPACITY';

const BORING_TOKENS = ['<strong>', '<em>', '<code>', '<b>', '<i>', '<think>', '</think>', '<|im_start|>', '<|im_end|>'];
const BORING_SYMBOLS = ['*', '**', '`', '```', '-', '–', '—', '_', '__', '~', '='];

const isBoringToken = (token: string) => {
  const trimmedToken = token.trim();
  return BORING_TOKENS.includes(trimmedToken) || BORING_SYMBOLS.includes(trimmedToken);
};

const isLorsa = (modelId: string) => LORSA_MODELS.includes(modelId);

const getNodeThresholdMin = (modelId: string) =>
  isLorsa(modelId) ? GRAPH_NODETHRESHOLD_MIN_LORSA : GRAPH_NODETHRESHOLD_MIN;
const getNodeThresholdMax = (modelId: string) =>
  isLorsa(modelId) ? GRAPH_NODETHRESHOLD_MAX_LORSA : GRAPH_NODETHRESHOLD_MAX;
const getNodeThresholdDefault = (modelId: string) =>
  isLorsa(modelId) ? GRAPH_NODETHRESHOLD_DEFAULT_LORSA : GRAPH_NODETHRESHOLD_DEFAULT;

const getEdgeThresholdMin = (modelId: string) =>
  isLorsa(modelId) ? GRAPH_EDGETHRESHOLD_MIN_LORSA : GRAPH_EDGETHRESHOLD_MIN;
const getEdgeThresholdMax = (modelId: string) =>
  isLorsa(modelId) ? GRAPH_EDGETHRESHOLD_MAX_LORSA : GRAPH_EDGETHRESHOLD_MAX;
const getEdgeThresholdDefault = (modelId: string) =>
  isLorsa(modelId) ? GRAPH_EDGETHRESHOLD_DEFAULT_LORSA : GRAPH_EDGETHRESHOLD_DEFAULT;

const getMaxFeatureNodesMin = (modelId: string) =>
  isLorsa(modelId) ? GRAPH_MAXFEATURENODES_MIN_LORSA : GRAPH_MAXFEATURENODES_MIN;
const getMaxFeatureNodesMax = (modelId: string) =>
  isLorsa(modelId) ? GRAPH_MAXFEATURENODES_MAX_LORSA : GRAPH_MAXFEATURENODES_MAX;
const getMaxFeatureNodesDefault = (modelId: string) =>
  isLorsa(modelId) ? GRAPH_MAXFEATURENODES_DEFAULT_LORSA : GRAPH_MAXFEATURENODES_DEFAULT;

interface FormValues {
  prompt: string;
  modelId: string;
  maxNLogits: number;
  desiredLogitProb: number;
  nodeThreshold: number;
  edgeThreshold: number;
  maxFeatureNodes: number;
  qkTopFraction: number;
  qkTopk: number;
  sourceSetName: string;
  slug: string;
}

interface GenerateGraphResponse {
  message: string;
  s3url: string;
  url: string;
  numNodes: number;
  numLinks: number;
}

// these are used for custom UI elements for instruct models
const GRAPH_INSTRUCT_QWEN = ['qwen3-4b'];
const GRAPH_INSTRUCT_GEMMA_3 = ['gemma-3-4b-it'];
const SLOWER_MODELS = ['gemma-3-4b-it', 'qwen3-1.7b'];

const isInstructModel = (id: string) => GRAPH_INSTRUCT_QWEN.includes(id) || GRAPH_INSTRUCT_GEMMA_3.includes(id);

// The chat turns to send to the graph server, or null when this isn't a chat.
//
// A trailing EMPTY assistant turn is deliberate and must survive: it leaves the
// model's turn open, which is what makes the graph show how the model answers.
// Drop it and the prompt ends on the user's turn, so the graph shows the model
// predicting what the user says next instead. Blank turns anywhere else are just
// half-finished edits.
const messagesToSend = (modelId: string, chatPrompts: ChatMessage[]): ChatMessage[] | null => {
  if (!isInstructModel(modelId) || chatPrompts.length === 0) {
    return null;
  }
  const lastIndex = chatPrompts.length - 1;
  const kept = chatPrompts.filter((m, i) => m.content.trim().length > 0 || (i === lastIndex && m.role === 'assistant'));
  // An open turn is only meaningful after something to continue from, so a chat
  // the user hasn't typed anything into yet is still "nothing to send".
  return kept.some((m) => m.content.trim().length > 0) ? kept : null;
};

// Helper component to observe Formik values and trigger tokenization. For
// instruct models it passes structured `messages` (the graph server renders the
// chat template); otherwise it passes the raw `prompt` string.
const FormikValuesObserver: React.FC<{
  prompt: string;
  modelId: string;
  sourceSetName: string;
  maxNLogits: number;
  desiredLogitProb: number;
  messages: GraphChatMessage[] | null;
  // Set while we still don't know what to tokenize (see `awaitingPromptParse`).
  paused: boolean;
  debouncedTokenize: _.DebouncedFunc<
    (
      modelId: string,
      prompt: string,
      sourceSetName: string,
      maxNLogits: number,
      desiredLogitProb: number,
      messages: GraphChatMessage[] | null,
    ) => void
  >;
}> = ({ prompt, modelId, sourceSetName, maxNLogits, desiredLogitProb, messages, paused, debouncedTokenize }) => {
  const messagesKey = messages ? JSON.stringify(messages) : '';
  useEffect(() => {
    if (paused) {
      // Also drop anything already queued against the pre-parse prompt.
      debouncedTokenize.cancel();
      return;
    }
    debouncedTokenize(modelId, prompt, sourceSetName, maxNLogits, desiredLogitProb, messages);
    // messagesKey stands in for `messages` (stable string) in the dep list.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prompt, modelId, maxNLogits, desiredLogitProb, messagesKey, paused, debouncedTokenize]);

  return null;
};

// Helper function to format seconds into "X min, Y sec"
const formatCountdown = (totalSeconds: number): string => {
  if (totalSeconds < 0) totalSeconds = 0;
  const m = Math.floor(totalSeconds / 60);
  const s = Math.round(totalSeconds % 60);

  if (m > 0) {
    return `~${m} min, ${s} sec`;
  }
  if (s === 0 && m === 0 && totalSeconds > 0) {
    // Handle cases like 0.5s rounding to 1s, but ensure it's not showing 0s for longer
    return '~1 sec';
  }
  return `~${s} sec`;
};

export default function GenerateGraphModal({ showGenerateModal }: { showGenerateModal: boolean }) {
  const { isGenerateGraphModalOpen, setIsGenerateGraphModalOpen, generateGraphModalPrompt } = useGraphModalContext();
  const { selectedModelId, selectedSourceSetName } = useGraphContext();
  const { globalModels } = useGlobalContext();
  const [generationResult, setGenerationResult] = useState<GenerateGraphResponse | null>(null);
  const [graphTokenizeResponse, setGraphTokenizeResponse] = useState<GraphTokenizeResponse | null>(null);
  const [estimatedTime, setEstimatedTime] = useState<number | null>(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [isTokenizing, setIsTokenizing] = useState(false);
  const [endsWithSpace, setEndsWithSpace] = useState(false);
  const [error, setError] = useState<React.ReactNode | null>(null);
  const [countdownTime, setCountdownTime] = useState<number | null>(null);
  const [showAdvancedSettings, setShowAdvancedSettings] = useState(false);
  const [chatPrompts, setChatPrompts] = useState<ChatMessage[]>([]);
  const [tokenizeError, setTokenizeError] = useState<string | null>(null);
  const [parsedChatKey, setParsedChatKey] = useState<string | null>(null);

  const session = useSession();
  const { setSignInModalOpen, getHasGraphsSourceSetsForModelId } = useGlobalContext();
  const formikRef = useRef<FormikProps<FormValues>>(null);

  useEffect(() => {
    if (showGenerateModal) {
      setIsGenerateGraphModalOpen(true);
    }
  }, [showGenerateModal, setIsGenerateGraphModalOpen]);

  const initialValues: FormValues = {
    prompt: generateGraphModalPrompt,
    modelId: selectedModelId || '',
    sourceSetName: selectedSourceSetName || '',
    maxNLogits: GRAPH_MAXNLOGITS_DEFAULT,
    desiredLogitProb: GRAPH_DESIREDLOGITPROB_DEFAULT,
    nodeThreshold: getNodeThresholdDefault(selectedModelId),
    edgeThreshold: getEdgeThresholdDefault(selectedModelId),
    maxFeatureNodes: getMaxFeatureNodesDefault(selectedModelId),
    qkTopFraction: GRAPH_QKTOPFRACTION_DEFAULT,
    qkTopk: GRAPH_QKTOPK_DEFAULT,
    slug: '',
  };

  // Identifies the parse below, so a render can tell whether `chatPrompts` is
  // already caught up with the prompt Remix seeded. Null when there's nothing to
  // parse (a from-scratch graph starts with an empty prompt).
  const chatParseKey =
    generateGraphModalPrompt && selectedModelId
      ? JSON.stringify([selectedModelId, selectedSourceSetName ?? '', generateGraphModalPrompt])
      : null;

  // The parse rewrites what we'd tokenize either way, so tokenizing before it
  // lands means two requests for one answer: on a chat model we send the turns
  // it recovers rather than the rendered string, and on a base model we adopt
  // the BOS-stripped prompt it echoes back. Only ever true for a Remix seed —
  // a from-scratch graph has no prompt to parse, so typing isn't held up.
  const awaitingPromptParse = chatParseKey !== null && chatParseKey !== parsedChatKey;

  // Remix flow: an existing graph's stored prompt is an already-rendered template
  // string, so it has to be turned back into editable chat turns. The graph
  // server does that against the model's own chat template, which is why no
  // per-family token knowledge lives here. A base model (or a plain-text prompt)
  // comes back as `messages: null`, leaving the raw prompt field in charge — but
  // still with the BOS-stripped string, which is the other half of the same job.
  useEffect(() => {
    if (!generateGraphModalPrompt || !selectedModelId) {
      setChatPrompts([]);
      return undefined;
    }
    let cancelled = false;
    (async () => {
      try {
        const response = await fetch('/api/graph/parse-chat-prompt', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            prompt: generateGraphModalPrompt,
            modelId: selectedModelId,
            sourceSetName: selectedSourceSetName || undefined,
          }),
        });
        if (cancelled) return;
        if (!response.ok) {
          setChatPrompts([]);
          return;
        }
        const json = await response.json();
        if (cancelled) return;
        setChatPrompts(Array.isArray(json.messages) ? (json.messages as ChatMessage[]) : []);
        // On a base model the raw textarea IS the prompt, and Remix seeded it
        // with the stored string, BOS and all. The server echoes that string
        // back stripped against the model's own tokenizer, so adopt it — unless
        // the user got a keystroke in first, in which case their edit wins.
        if (
          !isInstructModel(selectedModelId) &&
          typeof json.prompt === 'string' &&
          formikRef.current?.values.prompt === generateGraphModalPrompt
        ) {
          formikRef.current.setFieldValue('prompt', json.prompt);
        }
      } catch {
        if (!cancelled) setChatPrompts([]);
      } finally {
        // Every outcome, including a failed parse, releases the tokenize hold.
        if (!cancelled) setParsedChatKey(chatParseKey);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [generateGraphModalPrompt, selectedModelId, selectedSourceSetName, chatParseKey]);

  // eslint-disable-next-line react-hooks/exhaustive-deps
  const debouncedTokenize = useCallback(
    _.debounce(
      async (
        modelId: string,
        prompt: string,
        sourceSetName: string,
        maxNLogits: number,
        desiredLogitProb: number,
        messages: GraphChatMessage[] | null,
      ) => {
        const hasMessages = !!messages && messages.length > 0;
        if ((!prompt.trim() && !hasMessages) || !modelId) {
          setGraphTokenizeResponse(null);
          setEstimatedTime(null);
          setTokenizeError(null);
          setIsTokenizing(false);
          return;
        }
        try {
          setIsTokenizing(true);
          setTokenizeError(null);
          const response = await fetch('/api/graph/tokenize', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              modelId,
              // Instruct models send structured messages (server templates);
              // base models send the raw prompt string.
              ...(hasMessages ? { messages } : { prompt }),
              sourceSetName,
              maxNLogits,
              desiredLogitProb,
            }),
          });
          if (!response.ok) {
            let errorMessage = `Tokenization failed (HTTP ${response.status})`;
            try {
              const errorData = await response.json();
              errorMessage = errorData.message || errorData.error || errorMessage;
              if (errorData.details) {
                errorMessage += `: ${Array.isArray(errorData.details) ? errorData.details.join(', ') : errorData.details}`;
              }
            } catch {
              const text = await response.text().catch(() => '');
              if (text) errorMessage += `: ${text.slice(0, 200)}`;
            }
            throw new Error(errorMessage);
          }
          const data = (await response.json()) as GraphTokenizeResponse;
          // Use the server-rendered prompt for the trailing-space check (for
          // instruct models the frontend no longer has the rendered string).
          setEndsWithSpace((data.prompt ?? prompt).endsWith(' '));
          setGraphTokenizeResponse(data);
          if (data.input_tokens) {
            setEstimatedTime(
              getEstimatedTimeFromNumTokens(
                data.input_tokens.length,
                SLOWER_MODELS.includes(modelId),
                LORSA_MODELS.includes(modelId),
              ),
            );
          } else {
            setEstimatedTime(null);
          }
        } catch (e) {
          console.error('Tokenization error:', e);
          setGraphTokenizeResponse(null);
          setEstimatedTime(null);
          setTokenizeError(e instanceof Error ? e.message : 'An unknown error occurred during tokenization.');
        } finally {
          setIsTokenizing(false);
        }
      },
      1000,
    ),
    [],
  );

  // Effect for managing the countdown timer
  useEffect(() => {
    let intervalId: NodeJS.Timeout | undefined;

    if (isGenerating && estimatedTime !== null && estimatedTime > 0) {
      // Initialize countdownTime with the full estimatedTime (rounded to nearest second)
      setCountdownTime(Math.round(estimatedTime));

      intervalId = setInterval(() => {
        setCountdownTime((prevTime) => {
          if (prevTime === null || prevTime <= 1) {
            // Stop at 1 or 0
            if (intervalId) clearInterval(intervalId);
            return 0; // Set to 0 to indicate completion or very short duration
          }
          return prevTime - 1;
        });
      }, 1000);
    } else {
      // Clear interval if not generating or no valid estimate
      if (intervalId) {
        clearInterval(intervalId);
      }
      // Reset countdownTime if generation is not active
      if (!isGenerating) {
        setCountdownTime(null);
      }
    }

    return () => {
      if (intervalId) {
        clearInterval(intervalId);
      }
    };
  }, [isGenerating, estimatedTime]);

  const handleSubmit = async (values: FormValues, { setSubmitting }: FormikHelpers<FormValues>) => {
    setIsGenerating(true);
    setError(null);
    setGenerationResult(null);

    // remove generate param from url if it's there
    const url = new URL(window.location.href);
    url.searchParams.delete('generate');
    window.history.replaceState({}, '', url.toString());

    // Instruct models send structured chat turns; the graph server renders the
    // prompt string via the model's real chat template. `values.prompt` is a
    // plain-text mirror kept only for validation and is ignored server-side.
    const submitMessages = messagesToSend(values.modelId, chatPrompts);

    try {
      const response = await fetch('/api/graph/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...values,
          ...(submitMessages ? { messages: submitMessages } : {}),
        }),
      });

      const responseData = await response.json();
      if (!response.ok) {
        if (response.status === 429) {
          throw new Error('Rate limit exceeded. Users are limited to 10 graphs per hour - please try again later.');
        }
        if (response.status === 503) {
          throw new Error(AT_CAPACITY_ERROR);
        }
        throw new Error(responseData.message || responseData.error || 'Failed to generate graph.');
      }

      setGenerationResult(responseData as GenerateGraphResponse);
    } catch (e) {
      const errorMessage = e instanceof Error ? e.message : 'An unknown error occurred.';
      if (e instanceof Error && e.message === AT_CAPACITY_ERROR) {
        setError(
          <>
            Oops - looks like we are at capacity right now, please try again in a minute. You can also go to{' '}
            <a
              href="https://github.com/safety-research/circuit-tracer"
              target="_blank"
              rel="noopener noreferrer"
              className="text-sky-700 underline hover:text-sky-800"
            >
              https://github.com/safety-research/circuit-tracer
            </a>{' '}
            to run it yourself in Colab or on a local machine.
          </>,
        );
      } else {
        setError(errorMessage);
        setIsGenerating(false);
      }
    } finally {
      setIsGenerating(false);
      setSubmitting(false);
    }
  };

  const handleOpenChange = (open: boolean) => {
    if (!open && isGenerating) {
      return;
    }
    if (!open) {
      if (!generationResult) {
        setGraphTokenizeResponse(null);
        setChatPrompts([]);
        setEstimatedTime(null);
        setError(null);
        setTokenizeError(null);
        if (formikRef.current) {
          formikRef.current.resetForm();
        }
      }
    } else if (generationResult) {
      setGenerationResult(null);
      setError(null);
      setTokenizeError(null);
      if (formikRef.current) {
        formikRef.current.resetForm();
      }
    }
    setIsGenerateGraphModalOpen(open);
  };

  // Mirror the chat turns into the hidden Formik `prompt` field as a PLAIN
  // concatenation of message contents (no chat-template tokens). This only
  // satisfies the required/char-length validation and gives a stable value for
  // the tokenize observer to react to — the actual chat template is rendered
  // server-side from the structured `messages` we send, so this string is
  // ignored by the backend.
  //
  // Only chat mode owns the field. On a base model it IS the visible textarea,
  // so mirroring an empty turn list into it would wipe whatever seeded it —
  // which is what Remix does, moments before the parse resolves with no turns.
  useEffect(() => {
    if (!formikRef.current || !isInstructModel(formikRef.current.values.modelId)) return;
    const plain = chatPrompts.length === 0 ? '' : chatPrompts.map((m) => m.content).join('\n');
    formikRef.current.setFieldValue('prompt', plain);
  }, [chatPrompts]);

  return (
    <Dialog open={isGenerateGraphModalOpen} onOpenChange={handleOpenChange}>
      <DialogContent className="z-[10001] cursor-default gap-y-2 bg-white text-slate-700 sm:max-w-screen-lg">
        <DialogHeader className="text-center">
          <DialogTitle className="text-center">Generate New Graph</DialogTitle>
          <DialogDescription className="text-center text-xs text-slate-600">
            Generate a new attribution graph for a custom prompt using{' '}
            <a
              href="https://github.com/safety-research/circuit-tracer"
              target="_blank"
              rel="noopener noreferrer"
              className="text-sky-600 hover:text-sky-800 hover:underline"
            >
              circuit-tracer
            </a>
            .
          </DialogDescription>
        </DialogHeader>

        {!session?.data?.user && (
          <p className="mt-1 rounded-md bg-amber-100 p-3 py-2 text-xs text-amber-700">
            {`You aren't signed in, so you'll need to manually keep track of any graphs you generate. To automatically save graphs to your account, `}
            <Button
              variant="link"
              onClick={() => {
                setSignInModalOpen(true);
                setIsGenerateGraphModalOpen(false);
              }}
              className="h-auto cursor-pointer px-0 py-0 text-xs font-medium text-amber-800 underline md:text-xs"
            >
              sign up with one click
            </Button>
            .
          </p>
        )}
        {!generationResult ? (
          <Formik
            innerRef={formikRef}
            initialValues={initialValues}
            validationSchema={graphGenerateSchemaClient}
            onSubmit={handleSubmit}
          >
            {({ values, errors, touched, handleChange, handleBlur, setFieldValue, dirty }) => (
              <>
                <FormikValuesObserver
                  prompt={values.prompt}
                  modelId={values.modelId}
                  sourceSetName={values.sourceSetName}
                  maxNLogits={values.maxNLogits}
                  desiredLogitProb={values.desiredLogitProb}
                  messages={messagesToSend(values.modelId, chatPrompts)}
                  paused={awaitingPromptParse}
                  debouncedTokenize={debouncedTokenize}
                />

                <Form className="flex w-full flex-col gap-x-3">
                  <div className="flex w-full flex-col gap-x-5 pb-3 sm:flex-row">
                    <div className="flex-1">
                      <div className="mb-3 flex flex-row items-end justify-between gap-x-3">
                        <div className="flex flex-1 flex-row gap-x-3">
                          <div className="w-36">
                            <Label htmlFor="modelId" className="px-0 text-left text-xs">
                              Model
                            </Label>
                            <RadixSelect.Root
                              value={values.modelId}
                              onValueChange={(value: string) => {
                                setFieldValue('modelId', value);
                                setFieldValue('nodeThreshold', getNodeThresholdDefault(value));
                                setFieldValue('edgeThreshold', getEdgeThresholdDefault(value));
                                setFieldValue('maxFeatureNodes', getMaxFeatureNodesDefault(value));
                                setTimeout(() => {
                                  setFieldValue(
                                    'sourceSetName',
                                    getHasGraphsSourceSetsForModelId(value)[0]?.name ?? '',
                                  );
                                }, 100);
                                setGraphTokenizeResponse(null);
                                setChatPrompts([]);
                                setFieldValue('prompt', '');
                              }}
                              disabled={isGenerating}
                            >
                              <RadixSelect.Trigger
                                id="modelId"
                                className="mt-1 flex w-full items-center justify-between rounded-md border border-slate-300 px-3 py-2 text-xs text-slate-500 placeholder-slate-400 shadow-sm focus:border-sky-500 focus:outline-none focus:ring-1 focus:ring-sky-500 disabled:cursor-not-allowed disabled:opacity-50"
                              >
                                <RadixSelect.Value placeholder="Select a model" />
                                <RadixSelect.Icon className="text-slate-500">
                                  <ChevronDownIcon className="h-4 w-4" />
                                </RadixSelect.Icon>
                              </RadixSelect.Trigger>
                              <RadixSelect.Portal>
                                <RadixSelect.Content className="z-[20000] min-w-[8rem] overflow-hidden rounded-md border border-slate-200 bg-white text-slate-900 shadow-md">
                                  <RadixSelect.ScrollUpButton className="flex items-center justify-center py-1">
                                    <ChevronUpIcon className="h-4 w-4" />
                                  </RadixSelect.ScrollUpButton>
                                  <RadixSelect.Viewport className="divide-y divide-slate-200 p-1">
                                    {GRAPH_GENERATION_ENABLED_MODELS.map((model) => (
                                      <RadixSelect.Item
                                        key={model}
                                        value={model}
                                        className="relative flex w-full cursor-pointer select-none items-center rounded-sm px-3 py-2 text-xs text-slate-600 outline-none hover:bg-sky-100 focus:bg-slate-100 data-[disabled]:pointer-events-none data-[disabled]:opacity-50"
                                      >
                                        <RadixSelect.ItemText>
                                          <span className="font-mono font-medium text-sky-700">
                                            {globalModels[model]?.displayName || model}
                                          </span>
                                        </RadixSelect.ItemText>
                                      </RadixSelect.Item>
                                    ))}
                                  </RadixSelect.Viewport>
                                  <RadixSelect.ScrollDownButton className="flex items-center justify-center py-1">
                                    <ChevronDownIcon className="h-4 w-4" />
                                  </RadixSelect.ScrollDownButton>
                                </RadixSelect.Content>
                              </RadixSelect.Portal>
                            </RadixSelect.Root>
                            {errors.modelId && touched.modelId && (
                              <p className="mt-1 text-xs text-red-500">{errors.modelId}</p>
                            )}
                          </div>
                          <div className="flex-1">
                            <Label htmlFor="sourceSet" className="px-0 text-left text-xs">
                              Source Set
                            </Label>
                            <RadixSelect.Root
                              value={values.sourceSetName}
                              onValueChange={(value: string) => {
                                setFieldValue('sourceSetName', value);
                              }}
                              disabled={isGenerating}
                            >
                              <RadixSelect.Trigger
                                id="sourceSetName"
                                className="mt-1 flex w-full items-center justify-between rounded-md border border-slate-300 px-2 py-2 text-[10px] text-slate-500 placeholder-slate-400 shadow-sm focus:border-sky-500 focus:outline-none focus:ring-1 focus:ring-sky-500 disabled:cursor-not-allowed disabled:opacity-50"
                              >
                                <RadixSelect.Value
                                  placeholder={<span className="text-red-500">Select a source set</span>}
                                />
                                <RadixSelect.Icon className="text-slate-500">
                                  <ChevronDownIcon className="h-4 w-4" />
                                </RadixSelect.Icon>
                              </RadixSelect.Trigger>
                              <RadixSelect.Portal>
                                <RadixSelect.Content className="z-[20000] min-w-[8rem] overflow-hidden rounded-md border border-slate-200 bg-white text-slate-900 shadow-md">
                                  <RadixSelect.ScrollUpButton className="flex items-center justify-center py-1">
                                    <ChevronUpIcon className="h-4 w-4" />
                                  </RadixSelect.ScrollUpButton>
                                  <RadixSelect.Viewport className="divide-y divide-slate-200 p-1">
                                    {getHasGraphsSourceSetsForModelId(values.modelId).map((sourceSet) => (
                                      <RadixSelect.Item
                                        key={sourceSet.name}
                                        value={sourceSet.name}
                                        className="relative flex w-full cursor-pointer select-none flex-col items-start gap-y-1 rounded-sm px-3 py-2.5 text-xs text-slate-600 outline-none hover:bg-sky-100 focus:bg-slate-100 data-[disabled]:pointer-events-none data-[disabled]:opacity-50"
                                      >
                                        <RadixSelect.ItemText className="w-full text-left font-mono font-medium uppercase text-sky-700">
                                          <span className="font-mono font-medium text-sky-700">
                                            {sourceSet.name.toUpperCase()}
                                          </span>
                                        </RadixSelect.ItemText>
                                        <div className="w-full text-[10px] font-normal text-slate-500">
                                          {sourceSet.description} · {sourceSet.creatorName}
                                        </div>
                                      </RadixSelect.Item>
                                    ))}
                                  </RadixSelect.Viewport>
                                  <RadixSelect.ScrollDownButton className="flex items-center justify-center py-1">
                                    <ChevronDownIcon className="h-4 w-4" />
                                  </RadixSelect.ScrollDownButton>
                                </RadixSelect.Content>
                              </RadixSelect.Portal>
                            </RadixSelect.Root>
                            {errors.sourceSetName && touched.sourceSetName && (
                              <p className="mt-1 text-xs text-red-500">{errors.sourceSetName}</p>
                            )}
                          </div>
                        </div>
                        <Button
                          type="button"
                          variant="slateLight"
                          size="sm"
                          onClick={() => setShowAdvancedSettings(!showAdvancedSettings)}
                          disabled={isGenerating}
                          className="hidden h-9 px-3 text-[11px] leading-snug text-slate-600 hover:text-slate-700 sm:block"
                        >
                          Advanced
                        </Button>
                      </div>

                      {showAdvancedSettings && (
                        <div className="w-full">
                          {/* <div className="hidden items-center pt-0 sm:flex">
                          <div className="mr-3 flex-1 border-t border-slate-200" />
                          <span className="text-[11px] text-slate-500">Advanced Settings</span>
                          <div className="ml-3 flex-1 border-t border-slate-200" />
                        </div> */}
                          <div className="flex flex-row gap-x-3 pb-2 pt-1">
                            <div className="flex-1">
                              <Label htmlFor="slug" className="text-[11px]">
                                Custom Graph ID (Optional)
                              </Label>
                              <Input
                                id="slug"
                                name="slug"
                                value={values.slug}
                                onChange={(e) => {
                                  const val = e.target.value.toLowerCase().replace(/[^a-z0-9_-]/g, '');
                                  setFieldValue('slug', val);
                                }}
                                onKeyDown={(e) => {
                                  e.stopPropagation();
                                }}
                                onBlur={handleBlur}
                                disabled={isGenerating}
                                placeholder="my-graph"
                                className="mt-1 h-8 w-full border-slate-300 text-xs placeholder-slate-400 md:text-xs"
                                maxLength={50}
                              />
                              {errors.slug && touched.slug && (
                                <p className="mt-1 text-xs text-red-500">{errors.slug}</p>
                              )}
                            </div>
                            <div>
                              <Label
                                htmlFor="maxNLogits"
                                className="h-6 w-12 border-slate-300 px-0 text-center text-slate-600 md:text-[11px]"
                              >
                                Max # Logits
                              </Label>
                              <Input
                                id="maxNLogits"
                                name="maxNLogits"
                                type="number"
                                value={values.maxNLogits}
                                disabled={isGenerating}
                                onChange={handleChange}
                                onBlur={handleBlur}
                                className="mt-1 h-8 w-full border-slate-300 text-center text-xs md:text-xs"
                                min={GRAPH_MAXNLOGITS_MIN}
                                max={GRAPH_MAXNLOGITS_MAX}
                                step={1}
                              />
                              {errors.maxNLogits && touched.maxNLogits && (
                                <p className="mt-1 text-xs text-red-500">{errors.maxNLogits}</p>
                              )}
                            </div>
                          </div>

                          {/* Attribution Settings Group */}
                          <div className="space-y-0 pb-2 pt-3">
                            <div className="text-left text-[10px] font-medium uppercase leading-none text-slate-400">
                              Attribution
                            </div>
                            <div className="grid grid-cols-2 gap-4">
                              <div>
                                <Label
                                  htmlFor="desiredLogitProb"
                                  className="h-6 w-12 border-slate-300 px-0 text-left text-slate-500 md:text-[11px]"
                                >
                                  Desired Logit Probability
                                </Label>
                                <div className="mt-0.5 flex items-center space-x-2">
                                  <Input
                                    id="desiredLogitProb"
                                    name="desiredLogitProb"
                                    type="number"
                                    value={values.desiredLogitProb}
                                    onChange={handleChange}
                                    onBlur={handleBlur}
                                    disabled={isGenerating}
                                    className="h-6 w-12 border-slate-300 px-0 text-center text-slate-600 md:text-[11px]"
                                    min={GRAPH_DESIREDLOGITPROB_MIN}
                                    max={GRAPH_DESIREDLOGITPROB_MAX}
                                    step={0.01}
                                  />
                                  <RadixSlider.Root
                                    name="desiredLogitProb"
                                    value={[values.desiredLogitProb]}
                                    onValueChange={(newVal: number[]) => setFieldValue('desiredLogitProb', newVal[0])}
                                    min={GRAPH_DESIREDLOGITPROB_MIN}
                                    max={GRAPH_DESIREDLOGITPROB_MAX}
                                    disabled={isGenerating}
                                    step={0.01}
                                    className="relative flex h-4 w-full flex-1 touch-none select-none items-center"
                                  >
                                    <RadixSlider.Track className="relative h-1.5 w-full flex-grow overflow-hidden rounded-full bg-slate-200">
                                      <RadixSlider.Range className="absolute h-full rounded-full bg-sky-600" />
                                    </RadixSlider.Track>
                                    <RadixSlider.Thumb className="block h-4 w-4 rounded-full border-2 border-sky-600 bg-white shadow transition-colors focus:outline-none focus:ring-2 focus:ring-sky-500 focus:ring-offset-2 disabled:pointer-events-none disabled:opacity-50" />
                                  </RadixSlider.Root>
                                </div>
                                {errors.desiredLogitProb && touched.desiredLogitProb && (
                                  <p className="mt-1 text-xs text-red-500">{errors.desiredLogitProb}</p>
                                )}
                              </div>

                              {/* Max # Nodes */}
                              <div>
                                <Label
                                  htmlFor="maxFeatureNodes"
                                  className="h-6 w-12 border-slate-300 px-0 text-left text-slate-500 md:text-[11px]"
                                >
                                  Max # Nodes
                                </Label>
                                <div className="mt-0.5 flex items-center space-x-2">
                                  <Input
                                    id="maxFeatureNodes"
                                    name="maxFeatureNodes"
                                    type="number"
                                    value={values.maxFeatureNodes}
                                    onChange={handleChange}
                                    onBlur={handleBlur}
                                    disabled={isGenerating}
                                    className="h-6 w-12 border-slate-300 px-0 text-center text-slate-600 md:text-[11px]"
                                    min={getMaxFeatureNodesMin(values.modelId)}
                                    max={getMaxFeatureNodesMax(values.modelId)}
                                    step={1}
                                  />
                                  <RadixSlider.Root
                                    name="maxFeatureNodes"
                                    value={[values.maxFeatureNodes]}
                                    onValueChange={(newVal: number[]) => setFieldValue('maxFeatureNodes', newVal[0])}
                                    min={getMaxFeatureNodesMin(values.modelId)}
                                    max={getMaxFeatureNodesMax(values.modelId)}
                                    disabled={isGenerating}
                                    step={500}
                                    className="relative flex h-4 w-full flex-1 touch-none select-none items-center"
                                  >
                                    <RadixSlider.Track className="relative h-1.5 w-full flex-grow overflow-hidden rounded-full bg-slate-200">
                                      <RadixSlider.Range className="absolute h-full rounded-full bg-sky-600" />
                                    </RadixSlider.Track>
                                    <RadixSlider.Thumb className="block h-4 w-4 rounded-full border-2 border-sky-600 bg-white shadow transition-colors focus:outline-none focus:ring-2 focus:ring-sky-500 focus:ring-offset-2 disabled:pointer-events-none disabled:opacity-50" />
                                  </RadixSlider.Root>
                                </div>
                                {errors.maxFeatureNodes && touched.maxFeatureNodes && (
                                  <p className="mt-1 text-xs text-red-500">{errors.maxFeatureNodes}</p>
                                )}
                              </div>
                            </div>
                          </div>

                          {/* Pruning Settings Group */}
                          <div className="space-y-0 pb-3 pt-3">
                            <div className="text-left text-[10px] font-medium uppercase leading-none text-slate-400">
                              Pruning
                            </div>
                            <div className="grid grid-cols-2 gap-4">
                              {/* Node Threshold and Edge Threshold on same line */}
                              <div>
                                <Label
                                  htmlFor="nodeThreshold"
                                  className="h-6 w-12 border-slate-300 px-0 text-left text-slate-500 md:text-[11px]"
                                >
                                  Node Threshold
                                </Label>
                                <div className="mt-0.5 flex items-center space-x-2">
                                  <Input
                                    id="nodeThreshold"
                                    name="nodeThreshold"
                                    type="number"
                                    value={values.nodeThreshold}
                                    onChange={handleChange}
                                    onBlur={handleBlur}
                                    disabled={isGenerating}
                                    className="h-6 w-12 border-slate-300 px-0 text-center text-slate-600 md:text-[11px]"
                                    min={getNodeThresholdMin(values.modelId)}
                                    max={getNodeThresholdMax(values.modelId)}
                                    step={0.01}
                                  />
                                  <RadixSlider.Root
                                    name="nodeThreshold"
                                    value={[values.nodeThreshold]}
                                    onValueChange={(newVal: number[]) => setFieldValue('nodeThreshold', newVal[0])}
                                    min={getNodeThresholdMin(values.modelId)}
                                    max={getNodeThresholdMax(values.modelId)}
                                    disabled={isGenerating}
                                    step={0.01}
                                    className="relative flex h-4 w-full flex-1 touch-none select-none items-center"
                                  >
                                    <RadixSlider.Track className="relative h-1.5 w-full flex-grow overflow-hidden rounded-full bg-slate-200">
                                      <RadixSlider.Range className="absolute h-full rounded-full bg-sky-600" />
                                    </RadixSlider.Track>
                                    <RadixSlider.Thumb className="block h-4 w-4 rounded-full border-2 border-sky-600 bg-white shadow transition-colors focus:outline-none focus:ring-2 focus:ring-sky-500 focus:ring-offset-2 disabled:pointer-events-none disabled:opacity-50" />
                                  </RadixSlider.Root>
                                </div>
                                {errors.nodeThreshold && touched.nodeThreshold && (
                                  <p className="mt-1 text-xs text-red-500">{errors.nodeThreshold}</p>
                                )}
                              </div>
                              <div>
                                <Label
                                  htmlFor="edgeThreshold"
                                  className="h-6 w-12 border-slate-300 px-0 text-left text-slate-500 md:text-[11px]"
                                >
                                  Edge Threshold
                                </Label>
                                <div className="mt-0.5 flex items-center space-x-2">
                                  <Input
                                    id="edgeThreshold"
                                    name="edgeThreshold"
                                    type="number"
                                    value={values.edgeThreshold}
                                    onChange={handleChange}
                                    onBlur={handleBlur}
                                    disabled={isGenerating}
                                    className="h-6 w-12 border-slate-300 px-0 text-center text-slate-600 md:text-[11px]"
                                    min={getEdgeThresholdMin(values.modelId)}
                                    max={getEdgeThresholdMax(values.modelId)}
                                    step={0.01}
                                  />
                                  <RadixSlider.Root
                                    name="edgeThreshold"
                                    value={[values.edgeThreshold]}
                                    onValueChange={(newVal: number[]) => setFieldValue('edgeThreshold', newVal[0])}
                                    min={getEdgeThresholdMin(values.modelId)}
                                    max={getEdgeThresholdMax(values.modelId)}
                                    disabled={isGenerating}
                                    step={0.01}
                                    className="relative flex h-4 w-full flex-1 touch-none select-none items-center"
                                  >
                                    <RadixSlider.Track className="relative h-1.5 w-full flex-grow overflow-hidden rounded-full bg-slate-200">
                                      <RadixSlider.Range className="absolute h-full rounded-full bg-sky-600" />
                                    </RadixSlider.Track>
                                    <RadixSlider.Thumb className="block h-4 w-4 rounded-full border-2 border-sky-600 bg-white shadow transition-colors focus:outline-none focus:ring-2 focus:ring-sky-500 focus:ring-offset-2 disabled:pointer-events-none disabled:opacity-50" />
                                  </RadixSlider.Root>
                                </div>
                                {errors.edgeThreshold && touched.edgeThreshold && (
                                  <p className="mt-1 text-xs text-red-500">{errors.edgeThreshold}</p>
                                )}
                              </div>
                            </div>
                          </div>

                          {/* QK Tracing Settings Group (Lorsa models only) */}
                          {LORSA_MODELS.includes(values.modelId) && (
                            <div className="space-y-0 pb-3 pt-0">
                              <div className="grid grid-cols-2 gap-4">
                                <div>
                                  <Label
                                    htmlFor="qkTopFraction"
                                    className="h-6 w-12 border-slate-300 px-0 text-left text-slate-500 md:text-[11px]"
                                  >
                                    QK Top Fraction
                                  </Label>
                                  <div className="mt-0.5 flex items-center space-x-2">
                                    <Input
                                      id="qkTopFraction"
                                      name="qkTopFraction"
                                      type="number"
                                      value={values.qkTopFraction}
                                      onChange={handleChange}
                                      onBlur={handleBlur}
                                      disabled={isGenerating}
                                      className="h-6 w-12 border-slate-300 px-0 text-center text-slate-600 md:text-[11px]"
                                      min={GRAPH_QKTOPFRACTION_MIN}
                                      max={GRAPH_QKTOPFRACTION_MAX}
                                      step={0.05}
                                    />
                                    <RadixSlider.Root
                                      name="qkTopFraction"
                                      value={[values.qkTopFraction]}
                                      onValueChange={(newVal: number[]) => setFieldValue('qkTopFraction', newVal[0])}
                                      min={GRAPH_QKTOPFRACTION_MIN}
                                      max={GRAPH_QKTOPFRACTION_MAX}
                                      disabled={isGenerating}
                                      step={0.05}
                                      className="relative flex h-4 w-full flex-1 touch-none select-none items-center"
                                    >
                                      <RadixSlider.Track className="relative h-1.5 w-full flex-grow overflow-hidden rounded-full bg-slate-200">
                                        <RadixSlider.Range className="absolute h-full rounded-full bg-sky-600" />
                                      </RadixSlider.Track>
                                      <RadixSlider.Thumb className="block h-4 w-4 rounded-full border-2 border-sky-600 bg-white shadow transition-colors focus:outline-none focus:ring-2 focus:ring-sky-500 focus:ring-offset-2 disabled:pointer-events-none disabled:opacity-50" />
                                    </RadixSlider.Root>
                                  </div>
                                  {errors.qkTopFraction && touched.qkTopFraction && (
                                    <p className="mt-1 text-xs text-red-500">{errors.qkTopFraction}</p>
                                  )}
                                </div>
                                <div>
                                  <Label
                                    htmlFor="qkTopk"
                                    className="h-6 w-12 border-slate-300 px-0 text-left text-slate-500 md:text-[11px]"
                                  >
                                    QK Top K
                                  </Label>
                                  <div className="mt-0.5 flex items-center space-x-2">
                                    <Input
                                      id="qkTopk"
                                      name="qkTopk"
                                      type="number"
                                      value={values.qkTopk}
                                      onChange={handleChange}
                                      onBlur={handleBlur}
                                      disabled={isGenerating}
                                      className="h-6 w-12 border-slate-300 px-0 text-center text-slate-600 md:text-[11px]"
                                      min={GRAPH_QKTOPK_MIN}
                                      max={GRAPH_QKTOPK_MAX}
                                      step={1}
                                    />
                                    <RadixSlider.Root
                                      name="qkTopk"
                                      value={[values.qkTopk]}
                                      onValueChange={(newVal: number[]) => setFieldValue('qkTopk', newVal[0])}
                                      min={GRAPH_QKTOPK_MIN}
                                      max={GRAPH_QKTOPK_MAX}
                                      disabled={isGenerating}
                                      step={1}
                                      className="relative flex h-4 w-full flex-1 touch-none select-none items-center"
                                    >
                                      <RadixSlider.Track className="relative h-1.5 w-full flex-grow overflow-hidden rounded-full bg-slate-200">
                                        <RadixSlider.Range className="absolute h-full rounded-full bg-sky-600" />
                                      </RadixSlider.Track>
                                      <RadixSlider.Thumb className="block h-4 w-4 rounded-full border-2 border-sky-600 bg-white shadow transition-colors focus:outline-none focus:ring-2 focus:ring-sky-500 focus:ring-offset-2 disabled:pointer-events-none disabled:opacity-50" />
                                    </RadixSlider.Root>
                                  </div>
                                  {errors.qkTopk && touched.qkTopk && (
                                    <p className="mt-1 text-xs text-red-500">{errors.qkTopk}</p>
                                  )}
                                </div>
                              </div>
                            </div>
                          )}
                        </div>
                      )}

                      <div>
                        {GRAPH_INSTRUCT_QWEN.includes(values.modelId) ? (
                          <>
                            <Label htmlFor="prompt" className="text-xs">
                              Chat Messages to Complete
                            </Label>
                            <p className="mt-0.5 text-[11.5px] text-slate-500">
                              Click a message type to append to the chat conversation.
                            </p>
                            <Input
                              id="prompt"
                              name="prompt"
                              value={values.prompt}
                              onChange={handleChange}
                              onBlur={handleBlur}
                              type="hidden"
                            />
                            <div className="mb-3 mt-2 flex flex-col gap-y-1">
                              {chatPrompts.map((prompt, index) => (
                                <div
                                  key={index}
                                  className="mb-0 mt-0 flex flex-row items-center justify-center gap-x-2 text-xs"
                                >
                                  <div className="w-20 min-w-20 self-start rounded-md bg-slate-200 px-2 py-1.5 text-center text-[10px] font-medium uppercase leading-none text-slate-600">
                                    {prompt.role}
                                  </div>
                                  <div className="flex w-full flex-col">
                                    {prompt.role === 'assistant' ? (
                                      // assistant has two fields: think and content
                                      <>
                                        <div className="relative w-full">
                                          <ReactTextareaAutosize
                                            value={prompt.content.match(/<think>\n(.*?)\n<\/think>\n/s)?.[1] || ''}
                                            onChange={(e) => {
                                              setChatPrompts(
                                                chatPrompts.map((p, i) =>
                                                  i === index
                                                    ? {
                                                        ...p,
                                                        content: p.content.includes('<think>\n')
                                                          ? p.content.replace(
                                                              /<think>\n(.*?)\n<\/think>\n/s,
                                                              `<think>\n${e.target.value}\n</think>\n`,
                                                            )
                                                          : `<think>\n${e.target.value}\n</think>\n\n${p.content}`,
                                                      }
                                                    : p,
                                                ),
                                              );
                                            }}
                                            minRows={1}
                                            placeholder="Enter optional thinking text. Do not include <think> tags."
                                            onBlur={handleBlur}
                                            onKeyDown={(e) => {
                                              e.stopPropagation();
                                            }}
                                            disabled={isGenerating}
                                            className="w-full flex-1 resize-none rounded-md border border-slate-300 px-3 py-5 text-xs leading-normal text-slate-700 placeholder-slate-400 shadow-sm focus:border-sky-500 focus:ring-sky-500"
                                          />
                                          <div className="absolute left-2 top-[3px] text-[10px] text-slate-400">{`<think>`}</div>
                                          <div className="absolute bottom-[7px] left-2 text-[10px] text-slate-400">{`</think>`}</div>
                                        </div>
                                        <ReactTextareaAutosize
                                          value={
                                            prompt.content.includes('</think>\n\n')
                                              ? prompt.content.split('</think>\n\n')[1] || ''
                                              : prompt.content
                                          }
                                          minRows={1}
                                          onChange={(e) => {
                                            setChatPrompts(
                                              chatPrompts.map((p, i) =>
                                                i === index
                                                  ? {
                                                      ...p,
                                                      content: p.content.includes('</think>\n\n')
                                                        ? `${p.content.split('</think>\n\n')[0]}</think>\n\n${e.target.value}`
                                                        : e.target.value,
                                                    }
                                                  : p,
                                              ),
                                            );
                                          }}
                                          placeholder={`Enter the ${prompt.role} message.`}
                                          onBlur={handleBlur}
                                          onKeyDown={(e) => {
                                            e.stopPropagation();
                                          }}
                                          disabled={isGenerating}
                                          className="w-full flex-1 resize-none rounded-md border border-slate-300 px-3 py-2 text-xs leading-normal text-slate-700 placeholder-slate-400 shadow-sm focus:border-sky-500 focus:ring-sky-500"
                                        />
                                      </>
                                    ) : (
                                      <ReactTextareaAutosize
                                        value={prompt.content}
                                        minRows={1}
                                        onChange={(e) => {
                                          setChatPrompts(
                                            chatPrompts.map((p, i) =>
                                              i === index ? { ...p, content: e.target.value } : p,
                                            ),
                                          );
                                        }}
                                        placeholder={`Enter the ${prompt.role} message.`}
                                        onBlur={handleBlur}
                                        onKeyDown={(e) => {
                                          e.stopPropagation();
                                        }}
                                        disabled={isGenerating}
                                        className="w-full flex-1 resize-none rounded-md border border-slate-300 px-3 py-2 text-xs leading-normal text-slate-700 placeholder-slate-400 shadow-sm focus:border-sky-500 focus:ring-sky-500"
                                      />
                                    )}
                                  </div>
                                  <Button
                                    type="button"
                                    variant="destructive"
                                    size="sm"
                                    className="h-5 w-5 min-w-5 self-start px-0 text-xs"
                                    disabled={index !== chatPrompts.length - 1 || isGenerating}
                                    onClick={() => {
                                      setChatPrompts(chatPrompts.filter((_, i) => i !== index));
                                    }}
                                  >
                                    <X className="h-3 w-3" />
                                  </Button>
                                </div>
                              ))}
                            </div>
                            <div className="mt-0.5 flex w-full flex-row gap-x-2">
                              <Button
                                type="button"
                                variant="default"
                                size="sm"
                                className="h-9 flex-1 px-2 text-xs"
                                disabled={chatPrompts.length > 0 || isGenerating}
                                onClick={() => {
                                  setChatPrompts([...chatPrompts, { role: 'system', content: '' }]);
                                }}
                              >
                                + System
                              </Button>
                              <Button
                                type="button"
                                variant="default"
                                size="sm"
                                className="h-9 flex-1 px-2 text-xs"
                                disabled={
                                  isGenerating ||
                                  (chatPrompts.length === 0
                                    ? false
                                    : !(
                                        chatPrompts[chatPrompts.length - 1].role === 'system' ||
                                        chatPrompts[chatPrompts.length - 1].role === 'assistant'
                                      ) || chatPrompts[chatPrompts.length - 1].content.trim().length === 0) // user can only come after system or assistant
                                }
                                onClick={() => {
                                  setChatPrompts([...chatPrompts, { role: 'user', content: '' }]);
                                }}
                              >
                                + User
                              </Button>
                              <Button
                                type="button"
                                variant="default"
                                size="sm"
                                className="h-9 flex-1 px-2 text-xs"
                                disabled={
                                  isGenerating ||
                                  (chatPrompts.length > 0
                                    ? chatPrompts[chatPrompts.length - 1].role !== 'user' ||
                                      chatPrompts[chatPrompts.length - 1].content.trim().length === 0 // assistant can only come after user
                                    : true)
                                }
                                onClick={() => {
                                  setChatPrompts([
                                    ...chatPrompts,
                                    { role: 'assistant', content: '<think>\n\n</think>\n\n' },
                                  ]);
                                }}
                              >
                                + Assistant
                              </Button>
                            </div>
                          </>
                        ) : GRAPH_INSTRUCT_GEMMA_3.includes(values.modelId) ? (
                          <>
                            <Label htmlFor="prompt" className="text-xs">
                              Chat Messages to Complete
                            </Label>
                            <p className="mt-0.5 text-[11.5px] text-slate-500">
                              Click a message type to append to the chat conversation.
                            </p>
                            <Input
                              id="prompt"
                              name="prompt"
                              value={values.prompt}
                              onChange={handleChange}
                              onBlur={handleBlur}
                              type="hidden"
                            />
                            <div className="mb-3 mt-2 flex flex-col gap-y-1">
                              {chatPrompts.map((prompt, index) => (
                                <div
                                  key={index}
                                  className="mb-0 mt-0 flex flex-row items-center justify-center gap-x-2 text-xs"
                                >
                                  <div className="w-20 min-w-20 self-start rounded-md bg-slate-200 px-2 py-1.5 text-center text-[10px] font-medium uppercase leading-none text-slate-600">
                                    {prompt.role === 'assistant' ? 'model' : prompt.role}
                                  </div>
                                  <div className="flex w-full flex-col">
                                    <ReactTextareaAutosize
                                      value={prompt.content}
                                      minRows={1}
                                      onChange={(e) => {
                                        setChatPrompts(
                                          chatPrompts.map((p, i) =>
                                            i === index ? { ...p, content: e.target.value } : p,
                                          ),
                                        );
                                      }}
                                      placeholder={`Enter the ${prompt.role === 'assistant' ? 'model' : prompt.role} message.`}
                                      onBlur={handleBlur}
                                      onKeyDown={(e) => {
                                        e.stopPropagation();
                                      }}
                                      disabled={isGenerating}
                                      className="w-full flex-1 resize-none rounded-md border border-slate-300 px-3 py-2 text-xs leading-normal text-slate-700 placeholder-slate-400 shadow-sm focus:border-sky-500 focus:ring-sky-500"
                                    />
                                  </div>
                                  <Button
                                    type="button"
                                    variant="destructive"
                                    size="sm"
                                    className="h-5 w-5 min-w-5 self-start px-0 text-xs"
                                    disabled={index !== chatPrompts.length - 1 || isGenerating}
                                    onClick={() => {
                                      setChatPrompts(chatPrompts.filter((_, i) => i !== index));
                                    }}
                                  >
                                    <X className="h-3 w-3" />
                                  </Button>
                                </div>
                              ))}
                            </div>
                            <div className="mt-0.5 flex w-full flex-row gap-x-2">
                              <Button
                                type="button"
                                variant="default"
                                size="sm"
                                className="h-9 flex-1 px-2 text-xs"
                                disabled={
                                  isGenerating ||
                                  (chatPrompts.length === 0
                                    ? false
                                    : chatPrompts[chatPrompts.length - 1].role !== 'assistant' ||
                                      chatPrompts[chatPrompts.length - 1].content.trim().length === 0) // user can only come first or after assistant
                                }
                                onClick={() => {
                                  setChatPrompts([...chatPrompts, { role: 'user', content: '' }]);
                                }}
                              >
                                + User
                              </Button>
                              <Button
                                type="button"
                                variant="default"
                                size="sm"
                                className="h-9 flex-1 px-2 text-xs"
                                disabled={
                                  isGenerating ||
                                  (chatPrompts.length > 0
                                    ? chatPrompts[chatPrompts.length - 1].role !== 'user' ||
                                      chatPrompts[chatPrompts.length - 1].content.trim().length === 0 // model can only come after user
                                    : true)
                                }
                                onClick={() => {
                                  setChatPrompts([...chatPrompts, { role: 'assistant', content: '' }]);
                                }}
                              >
                                + Model
                              </Button>
                            </div>
                          </>
                        ) : (
                          <>
                            <Label htmlFor="prompt" className="text-xs">
                              Prompt to Complete
                            </Label>
                            <p className="mt-0.5 text-[11.5px] text-slate-500">
                              In general, you want your prompt to be missing a word at the end, because we want to
                              analyze how the model comes up with the word <strong>after</strong> your prompt. (Eg
                              &quot;The capital of the state containing Dallas is&quot;)
                            </p>
                            <ReactTextareaAutosize
                              id="prompt"
                              name="prompt"
                              minRows={3}
                              maxRows={6}
                              value={values.prompt}
                              onChange={handleChange}
                              onBlur={handleBlur}
                              onKeyDown={(e) => {
                                e.stopPropagation();
                              }}
                              disabled={isGenerating}
                              placeholder="Enter the prompt to visualize..."
                              className="mt-1 w-full resize-none rounded-md border border-slate-300 p-2 text-xs leading-normal text-slate-700 shadow-sm focus:border-sky-500 focus:ring-sky-500"
                              maxLength={GRAPH_MAX_PROMPT_LENGTH_CHARS}
                            />
                          </>
                        )}
                      </div>
                    </div>
                    <div className="flex-1">
                      {tokenizeError && (
                        <div className="mb-2 mt-1.5 rounded-md border border-red-200 bg-red-50 p-2.5 text-xs text-red-600">
                          <span className="font-medium">Tokenization error: </span>
                          {tokenizeError}
                        </div>
                      )}
                      {isTokenizing || awaitingPromptParse ? (
                        <div className="mt-1.5 flex w-full flex-row items-center justify-start gap-x-0.5 pb-2 text-xs text-sky-700">
                          <LoadingSquare className="mr-1 h-5 w-5" size={20} />
                          <div className="flex items-center justify-start">Tokenizing...</div>
                        </div>
                      ) : graphTokenizeResponse ? (
                        <div className="flex flex-col">
                          <div className="forceShowScrollBar mx-0 mb-2 mt-1 max-h-full flex-1 overflow-y-scroll text-xs text-slate-500">
                            <div className="text-[8px] font-medium uppercase text-slate-500">
                              {graphTokenizeResponse.input_tokens.length} TOKENS
                            </div>
                            <div className="">
                              {(() => {
                                const tokenGroups: string[][] = [];
                                let currentGroup: string[] = [];

                                graphTokenizeResponse.input_tokens.forEach((token) => {
                                  currentGroup.push(token);
                                  if (/\n/.test(token)) {
                                    tokenGroups.push(currentGroup);
                                    currentGroup = [];
                                  }
                                });

                                if (currentGroup.length > 0) {
                                  tokenGroups.push(currentGroup);
                                }

                                return tokenGroups.map((group, groupIdx) => (
                                  <div key={groupIdx} className="flex flex-wrap">
                                    {group.map((t, idx) => (
                                      <span
                                        key={`${t}-${groupIdx}-${idx}`}
                                        className="mx-0.5 my-0.5 rounded bg-slate-200 px-[5px] py-[1px] font-mono text-[10px] text-slate-700"
                                      >
                                        {t.toString().replaceAll(' ', '\u00A0').replaceAll('\n', '↵')}
                                      </span>
                                    ))}
                                    {/\n/.test(group[group.length - 1]) && <br />}
                                  </div>
                                ));
                              })()}
                            </div>
                          </div>
                          <div className="mb-0.5 text-[8px] font-medium uppercase text-slate-500">Next Token</div>
                          <div className="mb-2 flex flex-wrap gap-x-1.5 gap-y-[3px]">
                            {graphTokenizeResponse.salient_logits.slice(0, 5).map((logit, index) => (
                              <span
                                key={index}
                                className="whitespace-pre rounded bg-slate-200 px-[7px] py-[3px] text-xs"
                              >
                                <span className="whitespace-pre pr-1 font-mono text-slate-700">
                                  {logit.token.replaceAll(' ', '\u00A0').replaceAll('\n', '↵')}
                                </span>
                                <span className="whitespace-pre font-sans text-slate-400">
                                  {logit.probability.toFixed(2)}
                                </span>
                              </span>
                            ))}
                          </div>

                          {endsWithSpace && (
                            <div className="mb-1.5 mt-0 text-xs text-amber-600">
                              Warning: Your prompt ends with a space, which may result in an unexpected output because
                              tokens often already have a space prepended (eg{' '}
                              <span className="mx-0 whitespace-pre rounded bg-slate-200 px-[3px] py-[1px] font-mono text-[10px] text-slate-700">
                                {' '}
                                coffee
                              </span>
                              , not{' '}
                              <span className="mx-0 whitespace-pre rounded bg-slate-200 px-[3px] py-[1px] font-mono text-[10px] text-slate-700">
                                coffee
                              </span>
                              ). Consider removing the ending space.
                            </div>
                          )}
                          {graphTokenizeResponse.salient_logits.length > 0 &&
                            (graphTokenizeResponse.salient_logits[0].token.trim() === '' ? (
                              <div className="mb-1.5 mt-0 text-xs text-amber-600">
                                {/* "i like to   " will trigger this */}
                                Warning: The next most likely token is whitespace. This may not be an
                                &apos;interesting&apos; graph as spaces are not often an ideal example of a reasoning
                                conclusion.
                              </div>
                            ) : isBoringToken(graphTokenizeResponse.salient_logits[0].token) ? (
                              <div className="mb-1.5 mt-0 text-xs text-amber-600">
                                Warning: The next most likely token is a special token, markdown, or HTML/symbol. Double
                                check that this is the reasoning &apos;conclusion&apos; that you expect to see.
                              </div>
                            ) : (
                              <div className="mb-1.5 mt-0 text-xs text-slate-500">
                                Check the next tokens to make sure they are a satisfying &apos;conclusion&apos; to your
                                prompt. If it&apos;s a markdown or HTML tag, you should probably change your prompt.
                              </div>
                            ))}
                        </div>
                      ) : (
                        <div className="mt-1 pb-3 pt-0.5 text-xs text-slate-400">
                          Tokenized prompt and likely next tokens will appear here.
                        </div>
                      )}
                      {errors.prompt && touched.prompt && <p className="mt-1 text-xs text-red-500">{errors.prompt}</p>}
                      {graphTokenizeResponse &&
                        !isTokenizing &&
                        graphTokenizeResponse.input_tokens.length >
                          (LORSA_MODELS.includes(values.modelId) ? LORSA_MAX_TOKENS : GRAPH_MAX_TOKENS) && (
                          <p className="mt-1 text-xs text-red-500">
                            Prompt exceeds maximum token limit of{' '}
                            {LORSA_MODELS.includes(values.modelId) ? LORSA_MAX_TOKENS : GRAPH_MAX_TOKENS}.
                          </p>
                        )}
                      {isInstructModel(values.modelId) && chatPrompts.length === 0 && !awaitingPromptParse && (
                        <div className="mb-1.5 mt-0 text-xs text-amber-600">
                          {GRAPH_INSTRUCT_QWEN.includes(values.modelId) ? (
                            <>Click &quot;+ System&quot; or &quot;+ User&quot; to start creating a chat.</>
                          ) : (
                            <>Click &quot;+ User&quot; or &quot;+ Model&quot; to start creating a chat.</>
                          )}
                        </div>
                      )}
                    </div>
                  </div>

                  {error && <p className="mt-4 rounded-md bg-red-100 p-3 text-sm text-red-600">{error}</p>}

                  <div className="mt-2 flex flex-col items-center justify-between gap-y-3 border-t pt-4 text-xs sm:flex-row">
                    {isGenerating ? (
                      countdownTime !== null ? (
                        <div className="flex flex-row items-center justify-start gap-x-2 whitespace-pre text-xs leading-none text-slate-500 sm:text-sm">
                          <LoadingSquare className="h-6 w-6 sm:h-8 sm:w-8" size={32} />
                          Remaining time: {formatCountdown(countdownTime)}
                        </div>
                      ) : countdownTime === 0 ? (
                        <div className="text-xs text-slate-600 sm:text-sm">Remaining time: {formatCountdown(0)}</div>
                      ) : (
                        <div className="text-xs text-slate-600 sm:text-sm">Estimating time...</div>
                      )
                    ) : estimatedTime !== null && !generationResult ? (
                      <div className="flex flex-row items-center justify-start gap-x-1.5 whitespace-pre text-xs leading-none text-slate-500 sm:text-sm">
                        Estimated generation time:{' '}
                        {estimatedTime < 60
                          ? `~${Math.round(estimatedTime)} sec`
                          : `~${(estimatedTime / 60).toFixed(1)} min`}
                      </div>
                    ) : (
                      <div /> // Empty div to maintain layout for button alignment
                    )}
                    <div className="flex w-full flex-row justify-end gap-x-2">
                      <Button
                        type="button"
                        variant="outline"
                        onClick={() => {
                          if (formikRef.current) {
                            formikRef.current.resetForm({
                              values: {
                                ...initialValues,
                                prompt: '',
                                slug: '',
                              },
                            });
                            setGraphTokenizeResponse(null);
                            setEstimatedTime(null);
                            setError(null);
                            setTokenizeError(null);
                            setChatPrompts([]);
                          }
                        }}
                        disabled={isGenerating}
                        className="flex items-center justify-center gap-x-1.5 text-xs"
                        title="Reset to defaults"
                      >
                        Reset
                      </Button>
                      <Button
                        type="submit"
                        variant="emerald"
                        disabled={
                          isGenerating ||
                          !dirty ||
                          Object.keys(errors).length > 0 ||
                          (graphTokenizeResponse !== null &&
                            graphTokenizeResponse.input_tokens.length >
                              (LORSA_MODELS.includes(values.modelId) ? LORSA_MAX_TOKENS : GRAPH_MAX_TOKENS))
                        }
                        className="w-full text-xs sm:w-auto"
                      >
                        {isGenerating ? <>Generating...</> : 'Start Generation'}
                      </Button>
                    </div>
                  </div>
                </Form>
              </>
            )}
          </Formik>
        ) : (
          <div className="mt-2 flex w-full max-w-xl flex-col space-y-1.5 place-self-center self-center rounded-md bg-slate-50 p-3 pb-2">
            <h3 className="text-center text-base font-medium text-slate-800">Graph Generated Successfully</h3>
            <div className="flex w-full flex-row gap-x-2 gap-y-1">
              <p className="flex-1 text-center text-sm text-slate-700">{generationResult.numNodes} Nodes</p>
              <p className="flex-1 text-center text-sm text-slate-700">{generationResult.numLinks} Links</p>
            </div>
            <p className="pb-3 text-center text-xs">
              <a href={generationResult.url} rel="noopener noreferrer" className="break-all hover:underline">
                {generationResult.url}
              </a>
            </p>
            {/* <p className="text-xs text-slate-500">
              Raw S3 URL:{' '}
              <a
                href={generationResult.s3url}
                target="_blank"
                rel="noopener noreferrer"
                className="break-all text-sky-600 hover:underline"
              >
                {generationResult.s3url}
              </a>
            </p> */}
            <div className="mt-2 flex w-full flex-col gap-y-2 sm:flex-row sm:gap-x-2">
              <Button
                type="button"
                variant="outline"
                onClick={() => {
                  if (formikRef.current) {
                    formikRef.current.resetForm({
                      values: {
                        ...initialValues,
                        prompt: '',
                        slug: '',
                      },
                    });
                  }
                  setGenerationResult(null);
                  setGraphTokenizeResponse(null);
                  setEstimatedTime(null);
                  setError(null);
                  setTokenizeError(null);
                  setChatPrompts([]);
                }}
                disabled={isGenerating}
                className="flex items-center justify-center gap-x-1.5 text-xs"
                title="Reset to defaults"
              >
                Reset
              </Button>
              <Button
                onClick={() => {
                  window.location.href = generationResult.url;
                }}
                className="flex-1 bg-sky-600 text-sm hover:bg-sky-700 sm:w-auto"
              >
                Open Graph
              </Button>
              <Button
                onClick={() => {
                  window.open(generationResult.url, '_blank');
                  setIsGenerateGraphModalOpen(false);
                }}
                className="flex-1 bg-sky-600 hover:bg-sky-700 sm:w-auto"
              >
                Open Graph (New Tab)
              </Button>
            </div>
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
}
