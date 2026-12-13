#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#include <unordered_set>
#include <cassert>
#include <sstream>
#include <iostream>
using namespace std;
using W=string; static_assert(char(-1)<0);
mt19937 gen(13191226);
int draw(int n){assert(n>0);return int(gen()%n);}
int sign(){return draw(2)?1:-1;}
W norm(const W& w){
 int k=0,L=w.size();
 for(int j=1;j<L;j++)for(int h=0;h<L;h++){
   int a=w[(j+h)%L], b=w[(k+h)%L];
   if(a!=b){if(a<b)k=j;break;}
 }
 return w.substr(k)+w.substr(0,k);
}
string key(const W&w){auto z=norm(w);return string(z.begin(),z.end());}
int powmod(int a,int x){int r=1;while(x){if(x&1)r=r*a%1009;a=a*a%1009;x/=2;}return r;}
bool nonzero(const W&w,int n){
 int64_t m[8][8]={};
 for(int i=0;i<n;i++)m[i][i]=1;
 for(int a:w){
  int i=abs(a)-1,j=i+1;
  if(a<0)swap(i,j);
  for(int k=0;k<n-1;k++){int64_t u=m[i][k],v=m[j][k];m[i][k]=2*u-v;m[j][k]=u;}
 }
 int det=1;
 for(int i=0;i<n-1;i++){m[i][i]--;for(int j=0;j<n-1;j++)m[i][j]=(m[i][j]%1009+1009)%1009;}
 for(int i=0;i<n-1;i++){
  int k=i;while(k<n-1&&!m[k][i])k++;
  if(k==n-1)return true;
  if(k!=i){swap(m[k],m[i]);det=1009-det;}
  int a=m[i][i];det=det*a%1009; int inv=powmod(a,1007);
  for(int j=i+1;j<n-1;j++){
   int v=m[j][i]*inv%1009;
   for(int l=i;l<n-1;l++)m[j][l]=(m[j][l]-m[i][l]*v%1009+1009)%1009;
  }
 }
 return det!=1&&det!=1008;
}
W root(int n,int L,bool zero){
 W w;
 if(zero){
  for(int i=1;i<n;i++)w.insert(w.begin()+draw(i),i*sign());
  while(int(w.size())<L){
   int i=draw(w.size()+1),x=sign()*(draw(n-1)+1);
   w.insert(w.begin()+i,-x);w.insert(w.begin()+i,x);
  }
 }else{
  w.resize(L);int p[8];
  for(;;){
   for(int i=0;i<n;i++)p[i]=i;
   for(auto &t:w){int j=draw(n-1);t=sign()*(j+1);swap(p[j],p[j+1]);}
   int k=0,j=0;do{j=p[j];k++;}while(j);
   if(k==n&&nonzero(w,n))break;
  }
 }
 return w;
}
uint64_t support(int x,int L){
 uint64_t m=0;
 for(int i=0;i<=x%3;i++)m|=1ULL<<((x/3+i)%L);
 return m;
}
void move_at(W&w,int x){
 int n=w.size(),i=x/3,j=(i+1)%n,k=(j+1)%n;
 if(x%3==0)w[i]*=-1;
 else if(x%3==1){assert(abs(abs(w[i])-abs(w[j]))>1);swap(w[i],w[j]);}
 else {assert(w[i]==w[k]&&w[i]*w[j]>0&&abs(w[i]-w[j])==1);
 swap(w[i],w[j]);w[k]=w[i];}
}
bool neutral(W&w,vector<int>&p,int count){
 int n=w.size();vector<int> opts;
 for(int t=0;t<count;t++){
  opts.clear();
  for(int i=0;i<n;i++){
   int a=w[i],b=w[(i+1)%n],c=w[(i+2)%n];
   if(abs(abs(a)-abs(b))>1)opts.push_back(i*3+1);
   if(a==c&&a*b>0&&abs(a-b)==1)opts.push_back(i*3+2);
  }
  if(!p.empty())opts.erase(remove(opts.begin(),opts.end(),p.back()),opts.end());
  if(opts.empty())return false;
  int a=opts[draw(opts.size())];p.push_back(a);move_at(w,a);
 }
 return true;
}
int main(){
 ifstream input("exclude.txt");assert(input);
 unordered_set<string> deny,used;
 for(string line;getline(input,line);){
  istringstream in(line);W w;int x;while(in>>x)w.push_back(x);
  deny.insert(key(w));
 }
 assert(deny.size()==899);
 ofstream f("train.bin",ios::binary);assert(f);
 const int bins[15][2]={{4,11},{4,13},{4,15},{5,14},{5,16},{5,18},{6,15},{6,19},{6,23},{7,22},{7,26},{7,30},{8,25},{8,29},{8,33}};
 for(int epoch=0;epoch<80;epoch++){
  vector<int> order;
  for(int i=0;i<15;i++)order.insert(order.begin()+draw(i+1),i);
  for(int bin:order){
   auto [n,L]=bins[bin];
   for(int r=0;r<1024;){
    int role=(epoch*1024+r)%10;role=role<3?0:role<6?1:2;
    W a=root(n,L,role<2),b=a;
    vector<int> ops;
    int count=2+draw(9),pre=draw(count+1),cc=2+draw(4);
    if(!neutral(b,ops,pre))continue;
    uint64_t flips=0;
    for(int i=0;i<cc;i++){
      int j=draw(L);while(flips&(1ULL<<j))j=draw(L);
      flips|=1ULL<<j;ops.push_back(3*j);move_at(b,3*j);
    }
    if(!neutral(b,ops,count-pre)||!nonzero(b,n))continue;
    if(role==0){swap(a,b);reverse(ops.begin(),ops.end());}
    auto x=key(a),y=key(b);
    if(deny.count(x)||deny.count(y)||x==y||!used.emplace(x+y).second)continue;
    array<signed char,86> z={};
    z[0]=n;z[1]=L;z[2]=role;z[3]=cc;z[4]=ops.size();
    copy(a.begin(),a.end(),z.begin()+5);copy(b.begin(),b.end(),z.begin()+38);
    copy(ops.begin(),ops.end(),z.begin()+71);
    f.write(reinterpret_cast<char*>(z.data()),z.size());r++;
   }
  }
  if(epoch%10==9)cerr<<epoch+1<<" "<<used.size()<<endl;
 }
 assert(used.size()==1228800&&f.good());
}
