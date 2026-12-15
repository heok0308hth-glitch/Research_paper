/* estimators_bench.c - the five head-stage paths of the paper inside its own C harness:
 * inference | two-point FD ghost | forward-mode ghost (scalar read-out, k probes) |
 * forward-mode ghost with the matrix read-out (Prop. 5; same 2k rows) | fused exact gradient.
 * The first three kernels are the repository's, unchanged.  Build with -mprefer-vector-width=128
 * so that dot and axpy both run on four lanes, as NEON does.                                     */
#include "jvp_base.c"
#define RMAX 8
#define DMAX 1024
static inline void axpy4(real *y, real a, const real *x, int n){for(int i=0;i<n;i++) y[i]+=a*x[i];}
static double accR[TMAX][2*KMAX]; static real tgR[TMAX][2*KMAX];

/* rows: R (n2 x d) = [B ; sketch]; returns gA (d x r), gB (r x d) */
static double readout_kernel(const Prob *p,const real*R,const real*Sk,int r,const real*h0,const real*u,real*gA,real*gB){
    const int d=p->d,V=p->V,T=p->T,n2=2*p->k; real mx0[TMAX],tg0[TMAX]; double se0[TMAX]; real q[2*KMAX];
    memset(accR,0,sizeof accR);
    for(int t=0;t<T;t++){mx0[t]=-INFINITY;se0[t]=0;tg0[t]=0;}
    for(int v=0;v<V;v++){ const real*wv=p->W+(size_t)v*d;
        for(int j=0;j<n2;j++) q[j]=dot(R+(size_t)j*d,wv,d);
        for(int t=0;t<T;t++){ real s0=dot(p->h+(size_t)t*d,wv,d); double*a=accR[t];
            if(s0>mx0[t]){double c=(double)xexp(mx0[t]-s0);se0[t]*=c;for(int j=0;j<n2;j++)a[j]*=c;mx0[t]=s0;}
            double e=(double)xexp(s0-mx0[t]); se0[t]+=e; for(int j=0;j<n2;j++) a[j]+=e*q[j];
            if(v==p->y[t]){tg0[t]=s0;memcpy(tgR[t],q,sizeof(real)*n2);} } }
    double tot=0; for(int t=0;t<T;t++) tot+=(double)mx0[t]+log(se0[t])-(double)tg0[t];
    memset(gA,0,sizeof(real)*d*r); memset(gB,0,sizeof(real)*r*d);
    real M[RMAX][2*KMAX]; memset(M,0,sizeof M);
    for(int t=0;t<T;t++){ real c[2*KMAX]; for(int j=0;j<n2;j++) c[j]=(real)((accR[t][j]/se0[t]-tgR[t][j])/T);
        for(int i=0;i<r;i++){ axpy4(gA+(size_t)i*d,c[i],h0+(size_t)t*d,d);           /* dL/dA column i */
            for(int j=r;j<n2;j++) M[i][j]+=u[t*r+i]*c[j]; } }
    for(int i=0;i<r;i++) for(int j=r;j<n2;j++) axpy4(gB+(size_t)i*d,M[i][j],Sk+(size_t)(j-r)*d,d);
    return tot/T; }

static real *Gacc;
static double exact_kernel(const Prob *p,int r,const real*B,const real*h0,const real*u,real*gA,real*gB){
    const int d=p->d,V=p->V,T=p->T; real mx0[TMAX],tg0[TMAX]; double se0[TMAX];
    memset(Gacc,0,sizeof(real)*(size_t)T*d);
    for(int t=0;t<T;t++){mx0[t]=-INFINITY;se0[t]=0;tg0[t]=0;}
    for(int v=0;v<V;v++){ const real*wv=p->W+(size_t)v*d;
        for(int t=0;t<T;t++){ real s0=dot(p->h+(size_t)t*d,wv,d); real*a=Gacc+(size_t)t*d;
            if(s0>mx0[t]){real c=xexp(mx0[t]-s0);se0[t]*=c;for(int i=0;i<d;i++)a[i]*=c;mx0[t]=s0;}
            real e=xexp(s0-mx0[t]); se0[t]+=(double)e; axpy4(a,e,wv,d);
            if(v==p->y[t]) tg0[t]=s0; } }
    double tot=0; memset(gA,0,sizeof(real)*d*r); memset(gB,0,sizeof(real)*r*d);
    for(int t=0;t<T;t++){ tot+=(double)mx0[t]+log(se0[t])-(double)tg0[t];
        real*a=Gacc+(size_t)t*d; const real*wy=p->W+(size_t)p->y[t]*d; real c=(real)(1.0/se0[t]);
        for(int i=0;i<d;i++) a[i]=(a[i]*c-wy[i])/T;
        for(int i=0;i<r;i++){ axpy4(gB+(size_t)i*d,u[t*r+i],a,d); axpy4(gA+(size_t)i*d,dot(a,B+(size_t)i*d,d),h0+(size_t)t*d,d);} }
    return tot/T; }
static double cosv(const real*a,const real*b,int n){double x=0,y=0,z=0;for(int i=0;i<n;i++){x+=(double)a[i]*b[i];y+=(double)a[i]*a[i];z+=(double)b[i]*b[i];}return x/sqrt(y*z);}
static int cmpd(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return (x>y)-(x<y);}

int main(int argc,char**argv){
    int reps=argc>1?atoi(argv[1]):5; FILE*f=fopen(argc>2?argv[2]:"estimators.json","w"); const int r=8;
    static const int cfg[][4]={{896,32000,64,32},{896,32000,256,32},{896,151936,64,32},{896,151936,128,32}};
    fprintf(f,"{\"reps\":%d,\"rows\":[\n",reps);
    for(int c=0;c<4;c++){ Prob p; int d=cfg[c][0],V=cfg[c][1],T=cfg[c][2],k=cfg[c][3]; p.d=d;p.V=V;p.T=T;p.k=k;p.eps=1e-2f;
        p.W=malloc(sizeof(real)*(size_t)V*d); p.qw=malloc(sizeof(real)*k*d); p.vw=malloc(sizeof(real)*k*d); p.h=malloc(sizeof(real)*T*d);
        real*h0=malloc(sizeof(real)*T*d),*A=malloc(sizeof(real)*d*r),*B=malloc(sizeof(real)*r*d),*u=calloc(T*r,sizeof(real));
        p.ab=calloc((size_t)T*2*KMAX,sizeof(real)); p.y=malloc(sizeof(int)*T); Gacc=malloc(sizeof(real)*(size_t)T*d);
        for(size_t i=0;i<(size_t)V*d;i++)p.W[i]=(real)(0.02*nrand());
        for(int i=0;i<T*d;i++)h0[i]=nrand(); for(int i=0;i<d*r;i++){A[i]=nrand()/sqrtf(d);B[i]=(real)(0.02*nrand());}
        for(int t=0;t<T;t++){for(int i=0;i<r;i++){double s=0;for(int a=0;a<d;a++)s+=h0[t*d+a]*A[a*r+i];u[t*r+i]=s;}
            for(int a=0;a<d;a++){real s=h0[t*d+a];for(int i=0;i<r;i++)s+=u[t*r+i]*B[i*d+a];p.h[t*d+a]=s;} p.y[t]=(int)(xs64()%(uint64_t)V);}
        for(int j=0;j<k;j++){ real s[RMAX],s2[RMAX]; for(int i=0;i<r;i++){s[i]=(xs64()&1)?1:-1;s2[i]=(xs64()&1)?1:-1;}
            real*w=malloc(sizeof(real)*d); for(int a=0;a<d;a++){w[a]=(xs64()&1)?1:-1;p.vw[j*d+a]=(xs64()&1)?1:-1;real q=0;for(int i=0;i<r;i++)q+=s[i]*B[i*d+a];p.qw[j*d+a]=q;}
            for(int t=0;t<T;t++){double x=0,y=0;for(int a=0;a<d;a++)x+=h0[t*d+a]*w[a];for(int i=0;i<r;i++)y+=u[t*r+i]*s2[i];p.ab[(size_t)t*KMAX+j]=x;p.ab[(size_t)t*KMAX+KMAX+j]=y;} free(w);}
        int n2=2*k,m=n2-r; real*R=malloc(sizeof(real)*n2*d); memcpy(R,B,sizeof(real)*r*d);
        for(int i=0;i<m*d;i++)R[r*d+i]=((xs64()&1)?1.f:-1.f)/sqrtf(m);
        real*gA=malloc(sizeof(real)*d*r),*gB=malloc(sizeof(real)*d*r),*eA=malloc(sizeof(real)*d*r),*eB=malloc(sizeof(real)*d*r);
        real*gh=malloc(sizeof(real)*2*k);double*D=malloc(sizeof(double)*k); double tm[5][32]; volatile double sink=0; double L[5];
        for(int rep=-1;rep<reps;rep++){ double t0=now_ms();L[0]=infer_only(&p);double t1=now_ms();L[1]=fused_kernel(&p,gh);double t2=now_ms();L[2]=jvp_kernel(&p,D);
            double t3=now_ms();L[3]=readout_kernel(&p,R,R+(size_t)r*d,r,h0,u,gA,gB);double t4=now_ms();L[4]=exact_kernel(&p,r,B,h0,u,eA,eB);double t5=now_ms();
            if(rep>=0){tm[0][rep]=t1-t0;tm[1][rep]=t2-t1;tm[2][rep]=t3-t2;tm[3][rep]=t4-t3;tm[4][rep]=t5-t4;} sink+=L[0]; }
        double med[5];for(int i=0;i<5;i++){qsort(tm[i],reps,sizeof(double),cmpd);med[i]=tm[i][reps/2];}
        double cA=cosv(gA,eA,d*r),cB=cosv(gB,eB,d*r);
        printf("d%d V%d T%d k%d med ms inf %.1f fd %.1f jvp %.1f readout %.1f exact %.1f | /inf %.2f %.2f %.2f %.2f | cosA %.6f cosB %.4f losses %.6f %.6f %.6f\n",d,V,T,k,med[0],med[1],med[2],med[3],med[4],med[1]/med[0],med[2]/med[0],med[3]/med[0],med[4]/med[0],cA,cB,L[0],L[3],L[4]);fflush(stdout);
        fprintf(f,"%s{\"d\":%d,\"V\":%d,\"T\":%d,\"k\":%d,\"med_ms\":[%.2f,%.2f,%.2f,%.2f,%.2f],\"min_ms\":[%.2f,%.2f,%.2f,%.2f,%.2f],\"ratio_med\":[%.4f,%.4f,%.4f,%.4f],\"cosA\":%.8f,\"cosB\":%.5f,\"loss\":[%.8f,%.8f,%.8f]}",c?",\n":"",d,V,T,k,med[0],med[1],med[2],med[3],med[4],tm[0][0],tm[1][0],tm[2][0],tm[3][0],tm[4][0],med[1]/med[0],med[2]/med[0],med[3]/med[0],med[4]/med[0],cA,cB,L[0],L[3],L[4]);
        free(p.W);free(p.h);free(p.qw);free(p.vw);free(p.ab);free(p.y);free(Gacc);
    } fprintf(f,"\n],\"order\":[\"inference\",\"fd2\",\"jvp_scalar\",\"jvp_readout\",\"exact\"]}\n");fclose(f);return 0;}
