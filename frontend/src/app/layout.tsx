import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "MedVision-Quant 2027 — Genesis Local Clinical Workstation",
  description:
    "100% Offline Multi-Modal Medical Imaging, 4D Digital Twin & Edge-Quantized AI Workstation",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-obsidian text-slate-100 antialiased selection:bg-cyan-500/30 selection:text-cyan-200">
        {children}
      </body>
    </html>
  );
}
