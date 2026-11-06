/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["DM Sans", "sans-serif"],
        mono: ["IBM Plex Mono", "monospace"],
      },
      colors: {
        ink: "#102321",
        paper: "#f4f4ef",
        line: "#e2e5df",
        moss: "#527d64",
        mint: "#d9eadc",
        amber: "#e0aa4c",
        coral: "#c75e4a",
      },
      boxShadow: {
        panel: "0 12px 32px rgba(16, 35, 33, 0.055)",
      },
    },
  },
  plugins: [],
};