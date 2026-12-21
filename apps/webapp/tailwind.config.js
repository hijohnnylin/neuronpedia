/** @type {import('tailwindcss').Config} */
const plugin = require('tailwindcss/plugin');

// Tailwind's default breakpoints. They are declared as variants below, not as `theme.screens`,
// so that a `.force-mobile` subtree (for example one column of a split view) gets the mobile layout
// on a wide viewport. Tailwind registers screen variants after user plugins, so a plugin cannot
// override `sm` while `theme.screens` defines it.
const SCREENS = { sm: '640px', md: '768px', lg: '1024px', xl: '1280px', '2xl': '1536px' };

module.exports = {
  content: ['./app/**/*.{js,ts,jsx,tsx}', './components/**/*.{js,ts,jsx,tsx}'],
  future: {
    hoverOnlyWhenSupported: true,
  },
  theme: {
    screens: {},
    container: {
      screens: SCREENS,
    },
    extend: {
      maxWidth: Object.fromEntries(Object.entries(SCREENS).map(([name, width]) => [`screen-${name}`, width])),
      backgroundSize: {
        'size-200': '200% 200%',
      },
      backgroundPosition: {
        'pos-0': '0% 0%',
        'pos-100': '100% 100%',
      },
      colors: {
        current: 'currentColor',
        brown: '#634a52',
        lightbrown: '#baa3ab',
        verylightbrown: '#e4dbde',
        gBlue: '#4285f4',
        gGreen: '#34a853',
        gRed: '#fbbc05',
        gYellow: '#ea4335',
      },
      fontFamily: {
        display: ['var(--font-sf)', 'system-ui', 'sans-serif'],
        default: ['var(--font-inter)', 'system-ui', 'sans-serif'],
      },
      animation: {
        'collapsible-down': 'collapsible-down 0.2s ease-out',
        'collapsible-up': 'collapsible-up 0.2s ease-out',
        'accordion-down': 'accordion-down 0.2s ease-out',
        'accordion-up': 'accordion-up 0.2s ease-out',
        hide: 'hide 200ms ease-in',
        // Fade up and down
        'fade-up': 'fade-up 0.5s',
        'fade-down': 'fade-down 0.5s',
        // Tooltip
        'slide-up-fade': 'slide-up-fade 0.3s cubic-bezier(0.16, 1, 0.3, 1)',
        'slide-down-fade': 'slide-down-fade 0.3s cubic-bezier(0.16, 1, 0.3, 1)',
        slideDown: 'slideDown 300ms cubic-bezier(0.87, 0, 0.13, 1)',
        slideUp: 'slideUp 300ms cubic-bezier(0.87, 0, 0.13, 1)',
        overlayShow: 'overlayShow 150ms cubic-bezier(0.16, 1, 0.3, 1)',
        contentShow: 'contentShow 150ms cubic-bezier(0.16, 1, 0.3, 1)',
      },
      keyframes: {
        'collapsible-down': {
          from: { height: '0' },
          to: { height: 'var(--radix-collapsible-content-height)' },
        },
        'collapsible-up': {
          from: { height: 'var(--radix-collapsible-content-height)' },
          to: { height: '0' },
        },
        hide: {
          from: { opacity: 1 },
          to: { opacity: 0 },
        },
        overlayShow: {
          from: { opacity: 0 },
          to: { opacity: 1 },
        },
        contentShow: {
          from: { opacity: 0, transform: 'translate(-50%, -48%) scale(0.96)' },
          to: { opacity: 1, transform: 'translate(-50%, -50%) scale(1)' },
        },
        // Fade up and down
        'fade-up': {
          '0%': {
            opacity: 0,
            transform: 'translateY(10px)',
          },
          '80%': {
            opacity: 0.6,
          },
          '100%': {
            opacity: 1,
            transform: 'translateY(0px)',
          },
        },
        'fade-down': {
          '0%': {
            opacity: 0,
            transform: 'translateY(-10px)',
          },
          '80%': {
            opacity: 0.6,
          },
          '100%': {
            opacity: 1,
            transform: 'translateY(0px)',
          },
        },
        // Tooltip
        'slide-up-fade': {
          '0%': { opacity: 0, transform: 'translateY(6px)' },
          '100%': { opacity: 1, transform: 'translateY(0)' },
        },
        'slide-down-fade': {
          '0%': { opacity: 0, transform: 'translateY(-6px)' },
          '100%': { opacity: 1, transform: 'translateY(0)' },
        },
        slideDown: {
          from: { height: 0 },
          to: { height: 'var(--radix-accordion-content-height)' },
        },
        slideUp: {
          from: { height: 'var(--radix-accordion-content-height)' },
          to: { height: 0 },
        },
        'accordion-down': {
          from: { height: '0' },
          to: { height: 'var(--radix-accordion-content-height)' },
        },
        'accordion-up': {
          from: { height: 'var(--radix-accordion-content-height)' },
          to: { height: '0' },
        },
      },
    },
  },
  plugins: [
    require('@tailwindcss/container-queries'),
    require('@tailwindcss/forms'),
    require('tailwindcss-animated'),
    require('@tailwindcss/typography'),
    plugin(({ addVariant }) => {
      addVariant('radix-side-top', '&[data-side="top"]');
      addVariant('radix-side-bottom', '&[data-side="bottom"]');
    }),
    // `:where()` keeps the specificity of each responsive class the same as Tailwind's own.
    plugin(({ addVariant }) => {
      Object.entries(SCREENS).forEach(([name, minWidth]) => {
        addVariant(name, `@media (min-width: ${minWidth}) { &:where(:not(.force-mobile *)) }`);
      });
      Object.entries(SCREENS).forEach(([name, minWidth]) => {
        addVariant(`max-${name}`, [`@media not all and (min-width: ${minWidth}) { & }`, '&:where(.force-mobile *)']);
      });
    }),
    // Where the navbar's buttons fit at full size (a 1366px laptop). Below it they step down through
    // the screen variants above. Declared after them so it wins over `xl:` in the stylesheet.
    plugin(({ addVariant }) => {
      addVariant('nav-full', '@media (min-width: 1366px) { &:where(:not(.force-mobile *)) }');
    }),
  ],
};
