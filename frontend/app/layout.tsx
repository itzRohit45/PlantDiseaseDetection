import type { Metadata } from "next";
import { Inter, Poppins } from "next/font/google";
import Navbar from "@/components/ui/Navbar";
import Footer from "@/components/ui/Footer";
import "./globals.css";

const inter = Inter({ subsets: ["latin"], variable: "--font-inter" });
const poppins = Poppins({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-poppins",
});

export const metadata: Metadata = {
  title: "PlantGuard AI — Plant Disease Detection",
  description:
    "AI-powered plant disease detection system supporting 38 disease classes across 14 crops. Uses DenseNet+ResNet Ensemble deep learning, Digital Image Processing pipeline, and Fuzzy Logic severity grading.",
  keywords: [
    "plant disease detection",
    "AI agriculture",
    "DenseNet", "ResNet", "Ensemble",
    "PlantVillage",
    "crop health",
    "leaf disease",
    "fuzzy logic",
    "Grad-CAM",
  ],
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" suppressHydrationWarning className={`${inter.variable} ${poppins.variable}`}>
      <body className="font-sans bg-[#f0fdf4] min-h-screen flex flex-col">
        <Navbar />
        <main className="flex-1 pt-16">{children}</main>
        <Footer />
      </body>
    </html>
  );
}
