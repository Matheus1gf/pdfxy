import { Component, OnInit, OnDestroy } from '@angular/core';
import { Subject } from 'rxjs';
import { takeUntil } from 'rxjs/operators';
import { PdfService, UploadProgress } from '../../services/pdf.service';
import { APIResponse } from '../../models/pdf-models';

@Component({
  selector: 'app-upload',
  templateUrl: './upload.component.html',
  styleUrls: ['./upload.component.scss']
})
export class UploadComponent implements OnInit, OnDestroy {
  private destroy$ = new Subject<void>();
  
  selectedFile: File | null = null;
  isUploading = false;
  uploadProgress: UploadProgress = { loaded: 0, total: 0, percentage: 0 };
  uploadResult: APIResponse | null = null;
  errorMessage = '';
  dragOver = false;

  constructor(private pdfService: PdfService) {}

  ngOnInit(): void {
    // Observar progresso de upload
    this.pdfService.uploadProgress$
      .pipe(takeUntil(this.destroy$))
      .subscribe(progress => {
        this.uploadProgress = progress;
      });
  }

  ngOnDestroy(): void {
    this.destroy$.next();
    this.destroy$.complete();
  }

  onFileSelected(event: Event): void {
    const input = event.target as HTMLInputElement;
    if (input.files && input.files[0]) {
      this.handleFileSelection(input.files[0]);
    }
  }

  onDragOver(event: DragEvent): void {
    event.preventDefault();
    event.stopPropagation();
    this.dragOver = true;
  }

  onDragLeave(event: DragEvent): void {
    event.preventDefault();
    event.stopPropagation();
    this.dragOver = false;
  }

  onDrop(event: DragEvent): void {
    event.preventDefault();
    event.stopPropagation();
    this.dragOver = false;

    const files = event.dataTransfer?.files;
    if (files && files[0]) {
      this.handleFileSelection(files[0]);
    }
  }

  private handleFileSelection(file: File): void {
    // Validar arquivo
    const validation = this.pdfService.validateFile(file);
    if (!validation.valid) {
      this.errorMessage = validation.message || 'Arquivo inválido';
      this.selectedFile = null;
      return;
    }

    this.selectedFile = file;
    this.errorMessage = '';
    this.uploadResult = null;
  }

  uploadFile(): void {
    if (!this.selectedFile) {
      this.errorMessage = 'Nenhum arquivo selecionado';
      return;
    }

    // Verificar se já está fazendo upload
    if (this.isUploading) {
      return;
    }

    this.isUploading = true;
    this.errorMessage = '';
    this.uploadResult = null;

    console.log('Iniciando upload do arquivo:', this.selectedFile.name);

    this.pdfService.uploadAndProcess(this.selectedFile)
      .pipe(takeUntil(this.destroy$))
      .subscribe({
        next: (response) => {
          console.log('Resposta do upload:', response);
          if (response && response.success) {
            this.uploadResult = response;
            this.isUploading = false;
            console.log('Upload concluído com sucesso');
          } else {
            this.errorMessage = response?.message || 'Erro desconhecido';
            this.isUploading = false;
            console.error('Erro na resposta:', response);
          }
        },
        error: (error) => {
          console.error('Erro no upload:', error);
          this.errorMessage = 'Erro no processamento do arquivo: ' + (error.message || 'Erro desconhecido');
          this.isUploading = false;
        }
      });
  }

  downloadResult(): void {
    if (!this.uploadResult) {
      return;
    }

    const data = this.uploadResult.data as any;
    
    console.log('📊 Dados recebidos para download:', JSON.stringify(data, null, 2));
    
    // Converter campos para o formato padrão (elements)
    const pages: any[] = [];
    const fields = data?.fields || [];
    
    console.log('🔍 Campos encontrados:', fields.length);
    if (fields.length > 0) {
      console.log('📋 Primeiro campo exemplo:', fields[0]);
    }
    
    if (fields.length === 0) {
      // Se não temos campos, verificar se temos páginas com elementos
      if (data?.pages && Array.isArray(data.pages) && data.pages.length > 0) {
        // Verificar se já está no formato correto (com elements)
        if (data.pages[0]?.elements) {
          // Já está no formato correto
          pages.push(...data.pages);
        }
      }
    } else {
      // Agrupar campos por página
      const fieldsByPage: { [key: number]: any[] } = {};
      
      fields.forEach((field: any) => {
        const pageNum = field.page || field.page_number || field.pageNum || 1;
        if (!fieldsByPage[pageNum]) {
          fieldsByPage[pageNum] = [];
        }
        
        // Converter campo para elemento no formato padrão
        const element: any = {
          key: field.key || field.variable || field.predicted_variable || field.label || field.field_name || '',
        };
        
        // Adicionar point (coordenadas)
        if (field.point && typeof field.point === 'object') {
          element.point = {
            X: field.point.X || field.point.x || 0,
            Y: field.point.Y || field.point.y || 0
          };
        } else if (field.x !== undefined || field.y !== undefined) {
          element.point = {
            X: field.x || 0,
            Y: field.y || 0
          };
        } else if (field.coordinates) {
          element.point = {
            X: field.coordinates.x || field.coordinates.X || 0,
            Y: field.coordinates.y || field.coordinates.Y || 0
          };
        } else {
          // Se não temos coordenadas, usar 0,0
          element.point = { X: 0, Y: 0 };
        }
        
        // Adicionar format se disponível
        if (field.format || field.field_type) {
          element.format = field.format || field.field_type;
        }
        
        // Adicionar color se disponível
        if (field.color) {
          element.color = field.color;
        }
        
        // Adicionar font se disponível
        if (field.font) {
          element.font = field.font;
        }
        
        // Só adicionar se tiver uma key válida
        if (element.key) {
          fieldsByPage[pageNum].push(element);
        }
      });
      
      // Criar páginas ordenadas
      const sortedPages = Object.keys(fieldsByPage).map(Number).sort((a, b) => a - b);
      sortedPages.forEach(pageNum => {
        if (fieldsByPage[pageNum].length > 0) {
          pages.push({
            page: pageNum,
            elements: fieldsByPage[pageNum]
          });
        }
      });
    }
    
    // Criar JSON no formato padrão
    const jsonData = {
      numpages: data?.numpages || pages.length || 1,
      pages: pages
    };

    // Converter para JSON string
    const jsonString = JSON.stringify(jsonData, null, 2);
    const blob = new Blob([jsonString], { type: 'application/json' });
    
    // Criar link de download
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${this.selectedFile?.name?.replace('.pdf', '') || 'mapeamento'}_resultado.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(url);
  }

  clearSelection(): void {
    this.selectedFile = null;
    this.uploadResult = null;
    this.errorMessage = '';
    this.uploadProgress = { loaded: 0, total: 0, percentage: 0 };
  }

  getFileSize(): string {
    return this.selectedFile ? this.pdfService.formatFileSize(this.selectedFile.size) : '';
  }

  getProcessingTime(): string {
    return this.uploadResult?.stats?.processing_time 
      ? this.pdfService.formatProcessingTime(this.uploadResult.stats.processing_time)
      : '';
  }
}
