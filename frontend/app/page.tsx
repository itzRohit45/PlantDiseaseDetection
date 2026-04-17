"use client";

import { motion } from "framer-motion";
import Link from "next/link";
import { Upload, Cpu, Leaf, Microscope, Shield, Zap, BarChart3, Clock } from "lucide-react";
import { useEffect, useState } from "react";

const crops = [
  { name: "Apple", emoji: "🍎", classes: 4 }, { name: "Blueberry", emoji: "🫐", classes: 1 },
  { name: "Cherry", emoji: "🍒", classes: 2 }, { name: "Corn", emoji: "🌽", classes: 4 },
  { name: "Grape", emoji: "🍇", classes: 4 }, { name: "Orange", emoji: "🍊", classes: 1 },
  { name: "Peach", emoji: "🍑", classes: 2 }, { name: "Pepper", emoji: "🌶️", classes: 2 },
  { name: "Potato", emoji: "🥔", classes: 3 }, { name: "Raspberry", emoji: "🫐", classes: 1 },
  { name: "Soybean", emoji: "🫘", classes: 1 }, { name: "Squash", emoji: "🎃", classes: 1 },
  { name: "Strawberry", emoji: "🍓", classes: 2 }, { name: "Tomato", emoji: "🍅", classes: 10 },
];

const techBadges = ["TensorFlow", "DenseNet+ResNet", "OpenCV", "K-Means", "GLCM", "Fuzzy Logic", "FastAPI", "Next.js"];

function Counter({ end, duration = 2000 }: { end: number; duration?: number }) {
  const [count, setCount] = useState(0);
  useEffect(() => {
    let start = 0;
    const step = Math.ceil(end / (duration / 16));
    const timer = setInterval(() => {
      start += step;
      if (start >= end) { setCount(end); clearInterval(timer); }
      else setCount(start);
    }, 16);
    return () => clearInterval(timer);
  }, [end, duration]);
  return <>{count}</>;
}

export default function HomePage() {
  return (
    <div className="overflow-hidden">
      {/* HERO */}
      <section className="relative min-h-[90vh] flex items-center justify-center bg-gradient-to-br from-green-900 via-green-800 to-emerald-900 text-white">
        <div className="absolute inset-0 bg-[url('data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iNjAiIGhlaWdodD0iNjAiIHZpZXdCb3g9IjAgMCA2MCA2MCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48ZyBmaWxsPSJub25lIiBmaWxsLXJ1bGU9ImV2ZW5vZGQiPjxnIGZpbGw9IiMyMjI4MjIiIGZpbGwtb3BhY2l0eT0iMC4wOCI+PGNpcmNsZSBjeD0iMzAiIGN5PSIzMCIgcj0iMiIvPjwvZz48L2c+PC9zdmc+')] opacity-30" />
        <div className="relative z-10 max-w-5xl mx-auto text-center px-6">
          <motion.h1 initial={{ opacity: 0, y: 30 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.8 }} className="font-heading text-5xl md:text-7xl font-bold mb-6 leading-tight">
            Detect Plant Diseases{" "}
            <span className="bg-gradient-to-r from-green-300 to-emerald-300 bg-clip-text text-transparent">Instantly with AI</span>
          </motion.h1>
          <motion.p initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.3, duration: 0.7 }} className="text-lg md:text-xl text-green-100 max-w-2xl mx-auto mb-10">
            Upload a leaf photo and get instant disease identification, severity grading, treatment plans, and AI explainability — supporting 38 diseases across 14 crops.
          </motion.p>
          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.6, duration: 0.6 }} className="flex flex-wrap justify-center gap-4">
            <Link href="/detect" className="px-8 py-4 bg-green-500 hover:bg-green-400 rounded-xl text-lg font-semibold transition-all shadow-lg hover:shadow-xl hover:scale-105">
              Analyze a Leaf →
            </Link>
            <Link href="/diseases" className="px-8 py-4 bg-white/10 hover:bg-white/20 border border-white/30 rounded-xl text-lg font-semibold backdrop-blur transition-all">
              Browse Disease Library
            </Link>
          </motion.div>
        </div>
      </section>

      {/* STATS BAR */}
      <section className="py-12 bg-white shadow-sm">
        <div className="max-w-6xl mx-auto grid grid-cols-2 md:grid-cols-4 gap-8 px-6">
          {[
            { icon: <Microscope className="w-8 h-8" />, value: 38, label: "Disease Classes" },
            { icon: <Leaf className="w-8 h-8" />, value: 14, label: "Crops Supported" },
            { icon: <Shield className="w-8 h-8" />, value: 98, label: "% Accuracy", suffix: "%+" },
            { icon: <Zap className="w-8 h-8" />, value: 2, label: "Seconds Response", prefix: "<", suffix: "s" },
          ].map((stat, i) => (
            <motion.div key={i} initial={{ opacity: 0, y: 20 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ delay: i * 0.1 }} className="text-center">
              <div className="text-green-600 mb-2 flex justify-center">{stat.icon}</div>
              <div className="text-3xl font-bold text-gray-900">
                {stat.prefix}<Counter end={stat.value} />{stat.suffix}
              </div>
              <div className="text-sm text-gray-500 mt-1">{stat.label}</div>
            </motion.div>
          ))}
        </div>
      </section>

      {/* HOW IT WORKS */}
      <section className="py-20 bg-gray-50">
        <div className="max-w-6xl mx-auto px-6">
          <h2 className="font-heading text-3xl md:text-4xl font-bold text-center mb-12 text-gray-900">How It Works</h2>
          <div className="grid md:grid-cols-3 gap-8">
            {[
              { icon: <Upload className="w-10 h-10" />, title: "Upload a Leaf Photo", desc: "Take a photo of the affected leaf or drag-and-drop an image. We accept JPG, PNG, and WebP formats." },
              { icon: <Cpu className="w-10 h-10" />, title: "AI Analyzes the Image", desc: "Our 10-step DIP pipeline preprocesses the image, then a DenseNet+ResNet Ensemble classifies the disease with 98%+ accuracy." },
              { icon: <BarChart3 className="w-10 h-10" />, title: "Get Results & Treatment", desc: "Receive the disease name, severity grade via Fuzzy Logic, Grad-CAM visualization, and a complete treatment plan." },
            ].map((step, i) => (
              <motion.div key={i} initial={{ opacity: 0, y: 30 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ delay: i * 0.15 }} whileHover={{ scale: 1.03 }}
                className="bg-white rounded-2xl p-8 shadow-md hover:shadow-xl transition-all border border-gray-100">
                <div className="w-16 h-16 bg-green-100 rounded-xl flex items-center justify-center text-green-600 mb-4">{step.icon}</div>
                <div className="text-sm font-semibold text-green-600 mb-1">Step {i + 1}</div>
                <h3 className="text-xl font-bold text-gray-900 mb-2">{step.title}</h3>
                <p className="text-gray-600">{step.desc}</p>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* SUPPORTED CROPS */}
      <section className="py-20">
        <div className="max-w-6xl mx-auto px-6">
          <h2 className="font-heading text-3xl md:text-4xl font-bold text-center mb-12 text-gray-900">Supported Crops</h2>
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-7 gap-4">
            {crops.map((crop, i) => (
              <motion.div key={crop.name} initial={{ opacity: 0, scale: 0.8 }} whileInView={{ opacity: 1, scale: 1 }} viewport={{ once: true }} transition={{ delay: i * 0.05 }} whileHover={{ scale: 1.08 }}
                className="bg-white rounded-xl p-4 text-center shadow-sm hover:shadow-lg transition-all border border-gray-100 cursor-default">
                <div className="text-3xl mb-2">{crop.emoji}</div>
                <div className="font-semibold text-gray-800 text-sm">{crop.name}</div>
                <div className="text-xs text-gray-500">{crop.classes} classes</div>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* TECH STACK */}
      <section className="py-16 bg-white">
        <div className="max-w-4xl mx-auto px-6 text-center">
          <h2 className="font-heading text-2xl font-bold text-gray-900 mb-6">Powered By</h2>
          <div className="flex flex-wrap justify-center gap-3">
            {techBadges.map((tech) => (
              <span key={tech} className="px-4 py-2 bg-green-50 text-green-700 rounded-full text-sm font-medium border border-green-200">{tech}</span>
            ))}
          </div>
        </div>
      </section>

      {/* RESEARCH REFERENCE */}
      <section className="py-16 bg-gray-50">
        <div className="max-w-3xl mx-auto px-6">
          <div className="bg-white rounded-2xl p-8 shadow-md border border-gray-100">
            <h3 className="font-heading text-xl font-bold text-gray-900 mb-3">📄 Research Foundation</h3>
            <p className="text-gray-600 mb-4">
              Based on: <em>&quot;Analysis of Diseased Leaf Images using Digital Image Processing Techniques and SVM Classifier and Disease Severity Measurements using Fuzzy Logic&quot;</em>
              — IJSER, Volume 11, Issue 8, August 2020, by Alakananda Mukherjee, IIEST Shibpur.
            </p>
            <div className="bg-green-50 rounded-lg p-4 text-sm text-green-800">
              <strong>Our Extensions:</strong> Upgraded SVM → DenseNet+ResNet Ensemble deep learning, expanded from 2 potato diseases → 38 classes across 14 crops, added Grad-CAM explainability, and built a full-stack web application.
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
