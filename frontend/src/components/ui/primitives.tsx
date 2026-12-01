import React from 'react';
import { cva, type VariantProps } from 'class-variance-authority';
import { cn } from '@/lib/utils';

const buttonVariants = cva(
  'inline-flex items-center justify-center gap-1.5 rounded border text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-cyan-400 disabled:pointer-events-none disabled:opacity-45 cursor-pointer',
  {
    variants: {
      variant: {
        default: 'border-slate-700/80 bg-slate-900/90 text-slate-200 hover:border-cyan-500/50 hover:bg-slate-800',
        primary: 'border-cyan-500/60 bg-cyan-950/60 text-cyan-200 hover:bg-cyan-900/70',
        ghost: 'border-transparent bg-transparent text-slate-300 hover:bg-slate-800/80 hover:text-slate-100',
        warning: 'border-amber-500/50 bg-amber-950/40 text-amber-200 hover:bg-amber-950/60',
      },
      size: {
        sm: 'h-7 px-2.5 text-[11px]',
        md: 'h-8 px-3 text-xs',
        icon: 'h-7 w-7 p-0',
      },
    },
    defaultVariants: {
      variant: 'default',
      size: 'sm',
    },
  },
);

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {}

export function Button({ className, variant, size, ...props }: ButtonProps) {
  return <button className={cn(buttonVariants({ variant, size }), className)} {...props} />;
}

const badgeVariants = cva(
  'inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[10px] font-medium tracking-wide uppercase tabular-nums',
  {
    variants: {
      tone: {
        neutral: 'border-slate-700/80 bg-slate-900/90 text-slate-300',
        cyan: 'border-cyan-500/40 bg-cyan-950/50 text-cyan-300',
        blue: 'border-blue-500/40 bg-blue-950/50 text-blue-300',
        amber: 'border-amber-500/50 bg-amber-950/40 text-amber-300',
        red: 'border-red-500/50 bg-red-950/40 text-red-300',
        emerald: 'border-emerald-500/40 bg-emerald-950/40 text-emerald-300',
      },
    },
    defaultVariants: {
      tone: 'neutral',
    },
  },
);

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement>, VariantProps<typeof badgeVariants> {}

export function Badge({ className, tone, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ tone }), className)} {...props} />;
}

export function Input({ className, ...props }: React.InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      className={cn(
        'h-8 w-full rounded border border-slate-700/80 bg-slate-950/90 px-2.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-500/70 focus:outline-none',
        className,
      )}
      {...props}
    />
  );
}
