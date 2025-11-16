import { Injectable } from '@angular/core';
import { HttpClient, HttpEvent, HttpEventType, HttpProgressEvent } from '@angular/common/http';
import { Observable, BehaviorSubject } from 'rxjs';
import { map, catchError, filter } from 'rxjs/operators';
import { environment } from '../../environments/environment';
import { 
  APIResponse, 
  SystemStats, 
  HealthCheck, 
  PDFMapping 
} from '../models/pdf-models';

export interface UploadProgress {
  loaded: number;
  total: number;
  percentage: number;
}

@Injectable({
  providedIn: 'root'
})
export class PdfService {
  private readonly apiUrl = environment.apiUrl;
  private readonly backendUrl = environment.backendUrl;
  
  private uploadProgressSubject = new BehaviorSubject<UploadProgress>({ loaded: 0, total: 0, percentage: 0 });
  public uploadProgress$ = this.uploadProgressSubject.asObservable();

  constructor(private http: HttpClient) {}

  /**
   * Faz upload e processamento de um PDF
   */
  uploadAndProcess(file: File): Observable<APIResponse> {
    const formData = new FormData();
    formData.append('file', file);

    // Versão simplificada sem progress tracking para evitar problemas
    return this.http.post<APIResponse>(`${this.apiUrl}/upload`, formData).pipe(
      catchError(error => {
        console.error('Erro no upload:', error);
        throw error;
      })
    );
  }

  /**
   * Baixa um arquivo processado
   */
  downloadFile(filename: string): Observable<Blob> {
    return this.http.get(`${this.apiUrl}/download/${filename}`, {
      responseType: 'blob'
    });
  }

  /**
   * Obtém estatísticas do sistema
   */
  getSystemStats(): Observable<SystemStats> {
    return this.http.get<SystemStats>(`${this.apiUrl}/stats`);
  }

  /**
   * Verifica a saúde do sistema
   */
  healthCheck(): Observable<HealthCheck> {
    return this.http.get<HealthCheck>(`${this.apiUrl}/health`);
  }

  /**
   * Salva um arquivo no dispositivo do usuário
   */
  saveFile(blob: Blob, filename: string): void {
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    link.click();
    window.URL.revokeObjectURL(url);
  }

  /**
   * Valida se o arquivo é um PDF válido
   */
  validateFile(file: File): { valid: boolean; message?: string } {
    // Verificar tipo MIME
    if (file.type !== 'application/pdf') {
      return { valid: false, message: 'Apenas arquivos PDF são permitidos' };
    }

    // Verificar tamanho (50MB)
    const maxSize = 50 * 1024 * 1024; // 50MB
    if (file.size > maxSize) {
      return { valid: false, message: 'Arquivo muito grande. Máximo permitido: 50MB' };
    }

    // Verificar se o arquivo não está vazio
    if (file.size === 0) {
      return { valid: false, message: 'Arquivo vazio' };
    }

    return { valid: true };
  }

  /**
   * Formata tamanho de arquivo em bytes para formato legível
   */
  formatFileSize(bytes: number): string {
    if (bytes === 0) return '0 Bytes';
    
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  }

  /**
   * Formata tempo de processamento
   */
  formatProcessingTime(seconds: number): string {
    if (seconds < 1) {
      return `${Math.round(seconds * 1000)}ms`;
    } else if (seconds < 60) {
      return `${seconds.toFixed(2)}s`;
    } else {
      const minutes = Math.floor(seconds / 60);
      const remainingSeconds = seconds % 60;
      return `${minutes}m ${remainingSeconds.toFixed(1)}s`;
    }
  }
}
