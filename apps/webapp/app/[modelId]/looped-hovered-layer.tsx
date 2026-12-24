'use client';

import { createContext, ReactNode, useContext, useMemo, useState } from 'react';

// The layer that the release page's loop diagram highlights, along with the layers that have the same weights.
type HoveredLayer = {
  layer: number;
  // Also draw arrows to the layers that read it, and from the layers that it reads.
  showArrows: boolean;
  // A second layer to highlight the same way.
  otherLayer?: number;
};

const HoveredLayerContext = createContext<{
  hovered: HoveredLayer | null;
  setHovered: (hovered: HoveredLayer | null) => void;
}>({ hovered: null, setHovered: () => {} });

export function HoveredLayerProvider({ children }: { children: ReactNode }) {
  const [hovered, setHovered] = useState<HoveredLayer | null>(null);
  const value = useMemo(() => ({ hovered, setHovered }), [hovered]);
  return <HoveredLayerContext.Provider value={value}>{children}</HoveredLayerContext.Provider>;
}

export function useHoveredLayer() {
  return useContext(HoveredLayerContext);
}

// For the elements that highlight a layer when they're hovered or focused.
export function useHoverLayerHandlers(layer: number, showArrows: boolean, otherLayer?: number) {
  const { setHovered } = useHoveredLayer();
  const highlight = () => setHovered({ layer, showArrows, otherLayer });
  const clear = () => setHovered(null);
  return { onMouseEnter: highlight, onMouseLeave: clear, onFocus: highlight, onBlur: clear };
}
