import React from 'react';
import { AlertTriangle } from 'lucide-react';
import { Button } from '@/components/ui/primitives';

interface State {
  hasError: boolean;
  message: string;
}

export class GlobeErrorBoundary extends React.Component<{ children: React.ReactNode }, State> {
  state: State = { hasError: false, message: '' };

  static getDerivedStateFromError(error: Error): State {
    return {
      hasError: true,
      message: error.message || '3D globe encountered a rendering error.',
    };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div
          role="alert"
          className="flex flex-1 flex-col items-center justify-center bg-[#FFFFFF] border border-[#0B1220]/16 rounded-2xl p-8 text-center space-y-3"
        >
          <AlertTriangle className="h-7 w-7 text-[#946200]" aria-hidden="true" />
          <div className="max-w-md space-y-2">
            <h2 className="font-display text-xl font-semibold text-[#0B1220]">3D canvas unavailable</h2>
            <p className="text-base text-[#3B4558]">{this.state.message}</p>
            <p className="text-sm text-[#3B4558]">
              Catalog, telemetry, conjunction screening, and maneuver tools remain accessible.
            </p>
          </div>
          <Button variant="default" onClick={() => this.setState({ hasError: false, message: '' })}>
            Retry 3D canvas
          </Button>
        </div>
      );
    }
    return this.props.children;
  }
}
