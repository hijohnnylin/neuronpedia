import * as Tooltip from '@radix-ui/react-tooltip';
import { HTMLAttributes, ReactNode, useState } from 'react';

// One token with a tooltip on hover. A dashboard shows thousands of tokens, and a Radix tooltip on each is most of its
// render time, so the tooltip mounts only while its token is hovered.
export default function ActivationItemToken({
  className = '',
  tooltip,
  children,
  ...spanProps
}: HTMLAttributes<HTMLSpanElement> & { tooltip: ReactNode }) {
  const [isHovered, setIsHovered] = useState(false);
  return (
    <span
      {...spanProps}
      className={`relative ${className}`}
      onPointerEnter={(event) => {
        if (event.pointerType !== 'touch') setIsHovered(true);
      }}
      onPointerLeave={() => setIsHovered(false)}
    >
      {children}
      {isHovered && (
        <Tooltip.Provider skipDelayDuration={0} delayDuration={0}>
          <Tooltip.Root open disableHoverableContent onOpenChange={setIsHovered}>
            <Tooltip.Trigger asChild>
              <span className="pointer-events-none absolute inset-0" />
            </Tooltip.Trigger>
            {tooltip}
          </Tooltip.Root>
        </Tooltip.Provider>
      )}
    </span>
  );
}
