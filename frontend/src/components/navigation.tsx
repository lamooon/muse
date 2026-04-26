"use client";

import Link from "next/link";
import { Music } from "lucide-react";

export function Navigation() {
  return (
    <header className="sticky top-0 z-50 bg-white border-b border-border">
      <div className="max-w-[1600px] mx-auto px-6 flex items-center h-14">
        <Link href="/" className="flex items-center gap-2.5 group">
          <div className="w-8 h-8 rounded-lg bg-[#f50] flex items-center justify-center">
            <Music className="w-4.5 h-4.5 text-white" />
          </div>
          <span className="text-lg font-bold tracking-tight text-foreground">
            Muse
          </span>
        </Link>
      </div>
    </header>
  );
}
