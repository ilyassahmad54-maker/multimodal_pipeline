import type { Config } from "tailwindcss";

const config: Config = {
  darkMode: ["class"],
  content: [
    "./app/**/*.{ts,tsx}",
    "./components/**/*.{ts,tsx}",
    "./lib/**/*.{ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        base: {
          bg: "#0A0C0F",
          surface: "#111418",
          "surface-2": "#161A1F",
          raised: "#1B2026",
          border: "#232830",
          "border-soft": "#1B2026",
        },
        ink: {
          DEFAULT: "#EDEEF0",
          muted: "#9BA3AD",
          faint: "#5E6670",
        },
        signal: {
          DEFAULT: "#E3A23C",
          soft: "#E3A23C1A",
          dim: "#B9812E",
        },
        vision: "#6C9BF5",
        speech: "#5FCBC0",
        sentiment: "#E3A23C",
        topics: "#B18CF2",
        fusion: "#F2799A",
        pos: "#5FCBA6",
        neu: "#8891A0",
        neg: "#E5768A",
      },
      fontFamily: {
        sans: [
          "var(--font-inter)",
          "system-ui",
          "-apple-system",
          "sans-serif",
        ],
        mono: ["var(--font-mono)", "ui-monospace", "monospace"],
      },
      borderRadius: {
        xl: "14px",
        lg: "10px",
        md: "8px",
        sm: "6px",
      },
      boxShadow: {
        panel: "0 1px 0 0 rgba(255,255,255,0.02) inset",
        glow: "0 0 0 1px rgba(227,162,60,0.15), 0 8px 24px -8px rgba(227,162,60,0.25)",
      },
      keyframes: {
        "fade-in": {
          "0%": { opacity: "0", transform: "translateY(4px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
        "pulse-dot": {
          "0%, 100%": { opacity: "1" },
          "50%": { opacity: "0.35" },
        },
        shimmer: {
          "0%": { backgroundPosition: "-400px 0" },
          "100%": { backgroundPosition: "400px 0" },
        },
      },
      animation: {
        "fade-in": "fade-in 0.35s ease-out",
        "pulse-dot": "pulse-dot 2s ease-in-out infinite",
        shimmer: "shimmer 1.6s linear infinite",
      },
    },
  },
  plugins: [require("tailwindcss-animate")],
};

export default config;
