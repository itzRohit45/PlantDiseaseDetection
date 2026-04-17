import Link from "next/link";
import type { DiseaseInfo } from "@/lib/types";
import { Leaf, Bug, ChevronRight } from "lucide-react";

interface Props { disease: DiseaseInfo; }

export default function DiseaseCard({ disease }: Props) {
  return (
    <Link href={`/diseases/${disease.class_name}`}
      className="group block bg-white rounded-2xl shadow-sm hover:shadow-lg border border-gray-100 hover:border-green-200 transition-all overflow-hidden">
      <div className={`h-2 ${disease.is_healthy ? "bg-green-500" : "bg-orange-500"}`} />
      <div className="p-5">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-medium text-gray-500 bg-gray-100 px-2 py-0.5 rounded-full">{disease.crop}</span>
          {disease.is_healthy ? <Leaf className="w-4 h-4 text-green-500" /> : <Bug className="w-4 h-4 text-orange-500" />}
        </div>
        <h3 className="font-bold text-gray-800 group-hover:text-green-700 transition-colors mb-1">{disease.display_name}</h3>
        {!disease.is_healthy && (
          <p className="text-xs text-gray-500 italic mb-2">{disease.scientific_name}</p>
        )}
        <p className="text-sm text-gray-600 line-clamp-2 mb-3">{disease.about}</p>
        <div className="flex items-center text-sm text-green-600 font-medium group-hover:gap-2 transition-all">
          View Details <ChevronRight className="w-4 h-4" />
        </div>
      </div>
    </Link>
  );
}
