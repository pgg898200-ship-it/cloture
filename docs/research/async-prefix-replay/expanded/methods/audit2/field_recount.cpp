// Independent replay for raw BurstGPT and Parallel Workloads Archive records.
// Build with c++ -std=c++17 -O3. Pass source files as positional arguments.
// Completions sharing a timestamp are atomic, and gate(0) handles tiny tails.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
// 192 exact bits suffice for 20*2^128 and the next larger power of three.
using U192=array<uint64_t,3>;
void scale(U192& x,int m) {
    unsigned __int128 carry=0;
    for(int j=2;j>=0;--j) {
        carry+=static_cast<unsigned __int128>(x[j])*m;
        x[j]=static_cast<uint64_t>(carry);
        carry>>=64;
    }
    if(carry) throw runtime_error("integer overflow");
}
struct Job { long long start, end, key; bool positive; };
vector<int> make_cuts(int n) {
    vector<int> cuts(n+1,n+1);
    int w=0;
    U192 power={0,0,1},t={0,0,20};
    for(int i=1;i<=n;++i) {
        scale(t,2);
        while(power<t) { scale(power,3); ++w; }
        cuts[i]=w;
    }
    return cuts;
}
vector<string> split(string s) {
    vector<string> fields;
    string field;
    istringstream stream(s);
    while(getline(stream,field,',')) fields.push_back(field);
    return fields;
}
using Groups=map<string,vector<Job>>;
Groups read_jobs(string path,bool& burst) {
    Groups groups;
    ifstream input(path);
    if(!input) throw runtime_error("unreadable "+path);
    string line;
    string name=path.substr(path.find_last_of('/')+1);
    burst=name.find(".csv")!=string::npos;
    if(burst) getline(input,line);
    long long row=0;
    while(getline(input,line)) {
        ++row;
        if(line.empty()||line[0]==';') continue;
        if(burst) {
            auto f=split(line);
            if(f.size()!=8) throw runtime_error("unexpected CSV data");
            if(!f[7].empty() && f[7].back()=='\r') f[7].pop_back();
            const double timestamp=stod(f[0]);
            const long long start=timestamp, elapsed=stoll(f[2]), tokens=stoll(f[5]);
            if(timestamp!=start || elapsed<0 || tokens<0) throw runtime_error("invalid timestamp/label");
            groups[f[3]+" "+f[7]].push_back({start,start+elapsed,row,tokens>0});
        } else {
            istringstream record(line);
            long long id,submit,wait,run,status; string ignored;
            if(!(record>>id>>submit>>wait>>run)) throw runtime_error("malformed SWF line");
            for(int i=4;i<10;++i) record>>ignored;
            if(!(record>>status)) throw runtime_error("malformed status");
            if(submit<0 || wait<0 || run<=0 || (status!=1&&status!=0&&status!=5)) continue;
            groups[name].push_back({submit+wait,submit+wait+run,id,status==1});
        }
    }
    return groups;
}
// Returns 1 forced crossing, -1 forced absence, 0 unresolved.
int state(const Job* rows,int n,const vector<int>& h,long long time,int width,bool flip) {
    int known=0,possible=0,k=0;
    bool could=false;
    if(width!=1 && width!=-5) {
        while(k<n&&rows[k].end<=time) {
            known+=rows[k].positive!=flip; ++k;
            if(known>=h[k]) return 1;
        }
        if(known+n-k<h[n]) return -1;
        if(width==0) return 0;
        possible=known;
    }
    while(k<n) {
        int end;
        if(width==-5) {
            const array<int,5> boundaries={8,16,32,64,128};
            end=min(n,*upper_bound(boundaries.begin(),boundaries.end(),k));
        } else end=min(n,(k/width+1)*width);
        int wins=0,losses=0;
        for(int j=k;j<end;++j) if(rows[j].end<=time) {
            if(rows[j].positive!=flip) ++wins; else ++losses;
        }
        if(wins+losses==end-k && width!=-5) {
            for(;k<end;) {
                const bool won=rows[k].positive!=flip; ++k;
                known+=won; possible+=won;
                if(known>=h[k]) return 1;
                if(possible>=h[k]) could=true;
            }
        } else {
            const int high=end-k-losses;
            known+=wins;
            possible+=high;
            if(known>=h[end]) return 1;
            if(k+high>0&&possible>=h[k+high]) could=true;
            k=end;
        }
    }
    return could?0:-1;
}
long long when(const Job* data,int n,const vector<int>& h,const vector<long long>& times,int width,bool flip) {
    int lo=0,hi=times.size()-1;
    while(lo<hi) {
        int mid=(lo+hi)/2;
        if(state(data,n,h,times[mid],width,flip)) hi=mid; else lo=mid+1;
    }
    return times[lo];
}
double median(vector<long long> a) {
    if(a.empty()) return -1;
    sort(a.begin(),a.end());
    return (a[(a.size()-1)/2]+a[a.size()/2])/2.0;
}
struct Stats {
    int count=0,earlier=0,prelast=0;
    vector<long long> gain, block8, block32, locked_gain;
    void add(long long d,long long f,long long b,long long c,long long last) {
        if(d>f || d>b || d>c || b>f || c>f) throw runtime_error("ordering");
        ++count; earlier+=d<f; prelast+=d<last;
        gain.push_back(f-d); block8.push_back(b-d); block32.push_back(c-d);
        locked_gain.push_back(max(last,f)-max(last,d));
    }
};
int main(int argc,char**argv) {
    cout<<"source,offset,reverse_ties,flip,outcome,n_panels,earlier,before_last_launch,median_gain_s,median_block8_minus_exact_s,median_block32_minus_exact_s,median_gain_if_close_at_last_start_s\n";
    ofstream details;
    if(const char* out=getenv("PRIMARY_RECEIPTS")) {
        details.open(out);
        if(!details) throw runtime_error("cannot create receipts");
        details<<"source,index,n,flipped,yes,first_start,last_start,dual,fifo,width8,width32,five_bins\n";
    }
    for(int file=1;file<argc;++file) {
        bool burst;
        auto groups=read_jobs(argv[file],burst);
        for(auto& [name,rows]:groups) for(bool reverse:{false,true}) {
            sort(rows.begin(),rows.end(),[&](Job a,Job b){return a.start==b.start?(reverse?a.key>b.key:a.key<b.key):a.start<b.start;});
            for(int offset:{0,32,64}) for(bool flip:{false,true}) {
                if((flip||offset!=0)&&reverse) continue;
                if(offset&&flip) continue;
                map<int,Stats> stats;
                for(size_t start=offset;start<rows.size();start+=128) {
                    int n=min<size_t>(128,rows.size()-start);
                    if(n!=128 && !burst) break;
                    if(n!=128 && offset!=0) break;
                    static map<int,vector<int>> cut;
                    if(!cut.count(n)) cut[n]=make_cuts(n);
                    const auto& h=cut[n];
                    const Job* data=&rows[start];
                    vector<long long> clocks={data[0].start};
                    for(int i=0;i<n;++i) clocks.push_back(data[i].end);
                    sort(clocks.begin(),clocks.end());
                    const auto d=when(data,n,h,clocks,1,flip), f=when(data,n,h,clocks,0,flip);
                    const auto b=when(data,n,h,clocks,8,flip), c=when(data,n,h,clocks,32,flip);
                    int outcome=state(data,n,h,clocks.back(),1,flip);
                    if(outcome!=state(data,n,h,d,1,flip)||!outcome) throw runtime_error("settled mismatch");
                    if(details.is_open() && offset==0 && !reverse)
                        details<<name<<','<<start<<','<<n<<','<<flip<<','<<(outcome==1)<<','
                               <<data[0].start<<','<<data[n-1].start<<','<<d<<','<<f<<','<<b<<','<<c<<','<<min(f,when(data,n,h,clocks,-5,flip))<<'\n';
                    for(auto key:{0,outcome}) stats[key].add(d,f,b,c,data[n-1].start);
                }
                for(auto& [key,v]:stats)
                    cout<<name<<','<<offset<<','<<reverse<<','<<flip<<','<<key<<','<<v.count<<','<<v.earlier<<','<<v.prelast<<','
                        <<median(v.gain)<<','<<median(v.block8)<<','<<median(v.block32)<<','<<median(v.locked_gain)<<'\n';
            }
        }
    }
}
