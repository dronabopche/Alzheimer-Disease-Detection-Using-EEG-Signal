import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Alzheimer Detection Using EEG | LEAD-AI Diagnostic Platform",
  description: "Deep Learning Scalp EEG Diagnostic Platform for Alzheimer's Disease Detection",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body className="bg-black text-white font-sans antialiased overflow-x-hidden min-h-screen select-none">
        {children}
      </body>
    </html>
  );
}
