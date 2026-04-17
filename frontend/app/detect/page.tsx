"use client";

import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Loader2, Leaf } from "lucide-react";
import ImageUploader from "@/components/detection/ImageUploader";
import ResultCard from "@/components/detection/ResultCard";
import { predictDisease } from "@/lib/api";
import type { PredictionResponse } from "@/lib/types";

export default function DetectPage() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>("");
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [error, setError] = useState<string>("");

  const handleFileSelect = (file: File) => {
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setError("");
  };

  const handleFileRemove = () => {
    setSelectedFile(null);
    setPreviewUrl("");
    setResult(null);
    setError("");
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setIsLoading(true);
    setError("");
    try {
      const res = await predictDisease(selectedFile);
      setResult(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Analysis failed. Please try again.");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-b from-green-50 to-white">
      <div className="max-w-7xl mx-auto px-4 py-10">
        <div className="text-center mb-10">
          <h1 className="font-heading text-3xl md:text-4xl font-bold text-gray-900 mb-2">Disease Detection</h1>
          <p className="text-gray-600">Upload a leaf image to analyze it for diseases</p>
        </div>

        <div className="grid lg:grid-cols-2 gap-8">
          {/* LEFT PANEL — Upload */}
          <div className="space-y-6">
            <div className="bg-white rounded-2xl shadow-md p-6 border border-gray-100">
              <ImageUploader
                onFileSelect={handleFileSelect}
                onFileRemove={handleFileRemove}
                previewUrl={previewUrl}
                fileName={selectedFile?.name}
                fileSize={selectedFile?.size}
              />

              <button
                onClick={handleAnalyze}
                disabled={!selectedFile || isLoading}
                className="w-full mt-6 py-4 bg-green-600 hover:bg-green-500 disabled:bg-gray-300 disabled:cursor-not-allowed text-white rounded-xl font-semibold text-lg transition-all flex items-center justify-center gap-2 shadow-lg hover:shadow-xl"
              >
                {isLoading ? (
                  <>
                    <Loader2 className="w-5 h-5 animate-spin" />
                    Analyzing...
                  </>
                ) : (
                  <>
                    <Leaf className="w-5 h-5" />
                    Analyze Disease
                  </>
                )}
              </button>

              {error && (
                <div className="mt-4 p-3 bg-red-50 border border-red-200 rounded-lg text-red-700 text-sm">
                  {error}
                </div>
              )}
            </div>
          </div>

          {/* RIGHT PANEL — Results */}
          <div>
            <AnimatePresence mode="wait">
              {result ? (
                <motion.div
                  key="result"
                  initial={{ opacity: 0, x: 50 }}
                  animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0, x: 50 }}
                  transition={{ duration: 0.5 }}
                >
                  <ResultCard result={result} />
                </motion.div>
              ) : (
                <motion.div
                  key="placeholder"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  className="bg-white rounded-2xl shadow-md p-12 border border-gray-100 flex flex-col items-center justify-center min-h-[400px] text-center"
                >
                  <div className="w-20 h-20 bg-green-100 rounded-full flex items-center justify-center mb-4">
                    <Leaf className="w-10 h-10 text-green-500" />
                  </div>
                  <h3 className="text-xl font-semibold text-gray-700 mb-2">Upload a leaf image to get started</h3>
                  <p className="text-gray-500 max-w-sm">
                    Our AI will analyze the image using a 10-step DIP pipeline and a DenseNet+ResNet average ensemble model.
                  </p>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>
      </div>
    </div>
  );
}
