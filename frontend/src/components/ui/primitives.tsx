import React from 'react';
import { cva, type VariantProps } from 'class-variance-authority';
import { cn } from '@/lib/utils';

const buttonVariants = cva(
  'inline-flex items-center justify-center gap-2 rounded-[14px] border text-base font-medium focus-visible:outline-[3px] focus-visible:outline-offset-2 focus-visible:outline-[#0B1220] focus-visible:shadow-[0_0_0_2px_#FFFFFF] disabled:pointer-events-none disabled:opacity-40 cursor-pointer min-h-12 min-w-12 select-none whitespace-nowrap transition-[color,background-color,border-color,box-shadow,transform] duration-[120ms] ease-[cubic-bezier(0.2,0,0,1)] active:scale-[0.98]',
  {
    variants: {
      variant: {
        default:
          'border-[#0B1220]/20 bg-[#FFFFFF] text-[#0B1220] hover:border-[#0B1220] hover:bg-[#F3F5F9]',
        primary:
          'border-[#0B7A5C] bg-[#0B7A5C] text-[#FFFFFF] font-semibold hover:border-[#09644B] hover:bg-[#09644B] shadow-sm',
        ink:
          'border-[#0B1220] bg-[#0B1220] text-[#FFFFFF] font-semibold hover:bg-[#1E293B]',
        white:
          'border-[#0B1220]/25 bg-[#FFFFFF] text-[#0B1220] font-semibold hover:border-[#0B1220] hover:bg-[#F3F5F9]',
        glass:
          'border-[#0B1220]/16 bg-[#F3F5F9]/85 text-[#0B1220] hover:border-[#0B1220]/45 hover:bg-[#FFFFFF]',
        activeGlass:
          'glass-control-item glass-active-pill text-[#0B1220] font-semibold',
        activeGlassStandalone:
          'glass-control-item glass-active-pill-standalone text-[#0B1220] font-semibold',
        ghost:
          'border-transparent bg-transparent text-[#3B4558] hover:bg-[#0B1220]/[0.06] hover:text-[#0B1220]',
        warning:
          'border-[#946200]/35 bg-[#FEF7E6] text-[#7A5000] hover:bg-[#FDECC4]',
        danger:
          'border-[#C81E4B]/35 bg-[#FFF1F4] text-[#A8163D] hover:bg-[#FFE0E8]',
      },
      size: {
        sm: 'min-h-12 px-4 text-base',
        md: 'min-h-12 px-5 text-base',
        lg: 'min-h-14 px-6 text-base',
        icon: 'h-12 w-12 p-0 text-base',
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

export function Button({ className, variant, size, type = 'button', ...props }: ButtonProps) {
  return <button type={type} className={cn(buttonVariants({ variant, size }), className)} {...props} />;
}

const badgeVariants = cva(
  'inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-sm font-medium tabular-nums transition-colors',
  {
    variants: {
      tone: {
        neutral: 'border-[#0B1220]/16 bg-[#F3F5F9] text-[#0B1220]',
        mint: 'border-[#0B7A5C]/30 bg-[#ECFDF5] text-[#0B7A5C]',
        periwinkle: 'border-[#2F4BC0]/30 bg-[#EEF2FF] text-[#2F4BC0]',
        amber: 'border-[#946200]/30 bg-[#FEF7E6] text-[#946200]',
        coral: 'border-[#C2410C]/30 bg-[#FFF4ED] text-[#C2410C]',
        rose: 'border-[#C81E4B]/30 bg-[#FFF1F4] text-[#C81E4B]',
        cyan: 'border-[#0B7A5C]/30 bg-[#ECFDF5] text-[#0B7A5C]',
        blue: 'border-[#2F4BC0]/30 bg-[#EEF2FF] text-[#2F4BC0]',
        red: 'border-[#C81E4B]/30 bg-[#FFF1F4] text-[#C81E4B]',
        emerald: 'border-[#0B7A5C]/30 bg-[#ECFDF5] text-[#0B7A5C]',
        paperNeutral: 'border-black bg-white text-black',
        paperAmber: 'border-black bg-white text-black font-semibold',
        paperRed: 'border-black bg-white text-black font-semibold',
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

export const Input = React.forwardRef<HTMLInputElement, React.InputHTMLAttributes<HTMLInputElement>>(
  function Input({ className, ...props }, ref) {
    return (
      <input
        ref={ref}
        className={cn(
          'min-h-12 h-12 w-full rounded-xl border border-[#0B1220]/22 bg-[#FFFFFF] px-3.5 text-base text-[#0B1220] placeholder:text-[#3B4558]/70 transition-colors hover:border-[#0B1220]/50 focus:border-[#0B1220] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#0B1220] disabled:bg-[#F3F5F9] disabled:text-[#3B4558]',
          className,
        )}
        {...props}
      />
    );
  },
);

export function Select({ className, ...props }: React.SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select
      className={cn(
        'min-h-12 h-12 rounded-xl border border-[#0B1220]/22 bg-[#FFFFFF] px-3.5 text-base text-[#0B1220] transition-colors hover:border-[#0B1220]/50 focus:border-[#0B1220] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#0B1220] cursor-pointer disabled:bg-[#F3F5F9] disabled:text-[#3B4558]',
        className,
      )}
      {...props}
    />
  );
}

export function MetricReadout({
  label,
  value,
  sublabel,
  accent = 'default',
}: {
  label: string;
  value: React.ReactNode;
  sublabel?: string;
  accent?: 'default' | 'mint' | 'amber' | 'periwinkle' | 'coral' | 'rose' | 'electric' | 'crimson' | 'emerald' | 'cyan';
}) {
  const valueColor =
    accent === 'mint' || accent === 'electric' || accent === 'emerald' || accent === 'cyan'
      ? 'text-[#0B7A5C]'
      : accent === 'amber'
        ? 'text-[#946200]'
        : accent === 'coral'
          ? 'text-[#C2410C]'
          : accent === 'rose' || accent === 'crimson'
            ? 'text-[#C81E4B]'
            : accent === 'periwinkle'
              ? 'text-[#2F4BC0]'
              : 'text-[#0B1220]';

  return (
    <div className="min-w-0 space-y-1">
      <div className="text-sm font-medium text-[#3B4558]">{label}</div>
      <div
        className={cn(
          'font-display text-2xl sm:text-[1.75rem] font-semibold tracking-tight tabular-nums leading-none',
          valueColor,
        )}
      >
        {value}
      </div>
      {sublabel ? <div className="text-sm tabular-nums text-[#3B4558]">{sublabel}</div> : null}
    </div>
  );
}
