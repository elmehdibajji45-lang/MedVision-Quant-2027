import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        obsidian: "#060A12",
        panel: "#0D1422",
        panelElevated: "#111B2E",
        borderSubtle: "#1E293B",
        medCyan: "#06B6D4",
        medEmerald: "#10B981",
        medAmber: "#F59E0B",
        medCrimson: "#EF4444",
        medViolet: "#8B5CF6",
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "Segoe UI", "sans-serif"],
        mono: ["JetBrains Mono", "Cascadia Code", "Consolas", "monospace"],
      },
    },
  },
  plugins: [],
};

export default config;
