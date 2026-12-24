import SteererSimple from '../../../components/steer/steerer-simple';

// This page is made to be embedded elsewhere, so it keeps its model when the site's default steer model changes.
const EMBED_MODEL_ID = 'gemma-2-9b-it';

export default function Page() {
  return (
    <div className="flex h-full w-full flex-col items-center overflow-y-scroll bg-white px-0">
      <SteererSimple initialModelId={EMBED_MODEL_ID} excludedPresetNames={['👎 Negativity', '㊗️ Chinese']} />
    </div>
  );
}
