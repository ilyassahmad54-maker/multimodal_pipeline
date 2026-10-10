import type { Metadata } from "next";
import { Inter, IBM_Plex_Mono } from "next/font/google";
import "./globals.css";
import { Sidebar } from "@/components/sidebar";
import { TooltipProvider } from "@/components/ui/tooltip";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const plexMono = IBM_Plex_Mono({
  subsets: ["latin"],
  weight: ["400", "500"],
  variable: "--font-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "NCAI \u2014 Multimodal Video Intelligence",
  description:
    "Interface for the NCAI multimodal video analysis pipeline: vision, speech, sentiment, topics and temporal fusion.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className={`${inter.variable} ${plexMono.variable}`}>
      <body className="font-sans">
        <TooltipProvider>
          <Sidebar />
          <main className="ml-60 min-h-screen">{children}</main>
        </TooltipProvider>
      </body>
    </html>
  );
}
