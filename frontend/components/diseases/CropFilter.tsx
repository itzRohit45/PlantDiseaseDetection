interface Props {
  crops: string[];
  selected: string;
  onSelect: (crop: string) => void;
}

export default function CropFilter({ crops, selected, onSelect }: Props) {
  return (
    <div className="flex flex-wrap justify-center gap-2">
      {crops.map((crop) => (
        <button
          key={crop}
          onClick={() => onSelect(crop)}
          className={`px-4 py-2 rounded-lg text-sm font-medium transition-all ${
            selected === crop
              ? "bg-green-600 text-white shadow-sm"
              : "bg-white text-gray-600 hover:bg-gray-100 border border-gray-200"
          }`}
        >
          {crop}
        </button>
      ))}
    </div>
  );
}
