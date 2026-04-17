import { Leaf } from "lucide-react";
import Link from "next/link";

export default function Footer() {
  return (
    <footer className="bg-gray-900 text-gray-400 py-12 mt-auto">
      <div className="max-w-7xl mx-auto px-4">
        <div className="grid md:grid-cols-3 gap-8">
          <div>
            <div className="flex items-center gap-2 mb-3">
              <div className="w-8 h-8 bg-green-600 rounded-lg flex items-center justify-center">
                <Leaf className="w-4 h-4 text-white" />
              </div>
              <span className="font-heading font-bold text-lg text-white">PlantGuard AI</span>
            </div>
            <p className="text-sm">AI-powered plant disease detection supporting 38 diseases across 14 crops. Built with a DenseNet+ResNet Ensemble and Digital Image Processing.</p>
          </div>
          <div>
            <h4 className="font-semibold text-white mb-3">Quick Links</h4>
            <div className="space-y-1.5">
              <Link href="/detect" className="block text-sm hover:text-green-400 transition-colors">Disease Detection</Link>
              <Link href="/diseases" className="block text-sm hover:text-green-400 transition-colors">Disease Library</Link>
              <Link href="/about" className="block text-sm hover:text-green-400 transition-colors">About</Link>
            </div>
          </div>
          <div>
            <h4 className="font-semibold text-white mb-3">Research</h4>
            <p className="text-sm">Based on IJSER 2020 paper by Alakananda Mukherjee, IIEST Shibpur. Extended with an Ensemble Neural Network, Grad-CAM, and full-stack web app.</p>
          </div>
        </div>
        <div className="border-t border-gray-800 mt-8 pt-6 text-center text-xs">
          © {new Date().getFullYear()} PlantGuard AI — DIP Project
        </div>
      </div>
    </footer>
  );
}
