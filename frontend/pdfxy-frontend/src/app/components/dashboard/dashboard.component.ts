import { Component, OnInit, OnDestroy } from '@angular/core';
import { Subject, interval } from 'rxjs';
import { takeUntil } from 'rxjs/operators';
import { PdfService } from '../../services/pdf.service';
import { SystemStats, HealthCheck } from '../../models/pdf-models';

@Component({
  selector: 'app-dashboard',
  templateUrl: './dashboard.component.html',
  styleUrls: ['./dashboard.component.scss']
})
export class DashboardComponent implements OnInit, OnDestroy {
  private destroy$ = new Subject<void>();
  
  systemStats: SystemStats | null = null;
  healthCheck: HealthCheck | null = null;
  isLoading = true;
  errorMessage = '';

  constructor(private pdfService: PdfService) {}

  ngOnInit(): void {
    this.loadDashboardData();
    
    // Atualizar dados a cada 30 segundos
    interval(30000)
      .pipe(takeUntil(this.destroy$))
      .subscribe(() => {
        this.loadDashboardData();
      });
  }

  ngOnDestroy(): void {
    this.destroy$.next();
    this.destroy$.complete();
  }

  private loadDashboardData(): void {
    this.isLoading = true;
    this.errorMessage = '';

    // Carregar estatísticas e health check em paralelo
    this.pdfService.getSystemStats()
      .pipe(takeUntil(this.destroy$))
      .subscribe({
        next: (stats) => {
          this.systemStats = stats;
          this.isLoading = false;
        },
        error: (error) => {
          console.error('Erro ao carregar estatísticas:', error);
          this.errorMessage = 'Erro ao carregar dados do sistema';
          this.isLoading = false;
        }
      });

    this.pdfService.healthCheck()
      .pipe(takeUntil(this.destroy$))
      .subscribe({
        next: (health) => {
          this.healthCheck = health;
        },
        error: (error) => {
          console.error('Erro no health check:', error);
        }
      });
  }

  refreshData(): void {
    this.loadDashboardData();
  }

  getStatusColor(status: string): string {
    switch (status) {
      case 'healthy':
        return 'success';
      case 'unhealthy':
        return 'danger';
      default:
        return 'warning';
    }
  }

  getStatusIcon(status: string): string {
    switch (status) {
      case 'healthy':
        return '✅';
      case 'unhealthy':
        return '❌';
      default:
        return '⚠️';
    }
  }

  formatFileSize(bytes: number): string {
    return this.pdfService.formatFileSize(bytes);
  }

  formatTimestamp(timestamp: string): string {
    return new Date(timestamp).toLocaleString('pt-BR');
  }
}
