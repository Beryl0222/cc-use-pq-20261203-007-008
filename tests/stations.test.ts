import {strict as a} from 'node:assert';
import test from 'node:test';
import {readProblem} from '../src/domain/problem.js';
import {crossStationFit} from '../src/analysis/stations.js';
import {close} from './support.js';

function station(name: string, base = 0) {
  return readProblem({
    name,
    left:[{id:'a',group:'yard',mass:1},{id:'b',group:'yard',mass:1}],
    right:[{id:'x',group:'line',mass:1},{id:'y',group:'line',mass:1}],
    features:['cold','common'],
    coefficients:[0,0],
    temperature:1,
    arcs:[
      {id:'ax',from:'a',to:'x',base,feature:[1,1]},
      {id:'ay',from:'a',to:'y',base:base+2,feature:[0,1]},
      {id:'bx',from:'b',to:'x',base:base+2,feature:[0,1]},
      {id:'by',from:'b',to:'y',base,feature:[1,1]},
    ],
  });
}

const docs = (prefix: string, value = .6, future = false) => [
  {arc:'ax',value,weight:1,source:prefix+'-1',future},
  {arc:'by',value,weight:1,source:prefix+'-2',future},
];

function threeStations() {
  return {
    stations:[
      {name:'east',problem:station('east'),observations:docs('e')},
      {name:'west',problem:station('west',.2),observations:docs('w')},
      {name:'north',problem:station('north'),observations:docs('n',.6,true)},
    ],
    localRidge:.001,
    rounds:40,
    evaluations:400,
  };
}

test('共同有证的公共特征跨站拟合，未来站只作证据不参与拟合', () => {
  const request=threeStations();
  request.stations[2].problem.name='north';
  const result=crossStationFit(request);
  const cold=result.common.find(row => row.feature==='cold')!;
  a.equal(cold.shareable,true);
  a.equal(cold.reason,'shared');
  a.ok(Number.isFinite(cold.value));
  a.deepEqual(result.evidence.sources.trained,['e-1','e-2','w-1','w-2']);
  a.deepEqual(result.evidence.sources.future,['n-1','n-2']);
  a.equal(result.evidence.state,'cross-station');
  a.deepEqual(result.evidence.quotedStations,['north']);
  a.equal(result.evidence.improved,true);
  a.ok(result.evidence.initialError! > result.evidence.finalError!);
  const west=result.local.find(row => row.station==='west')!;
  const east=result.local.find(row => row.station==='east')!;
  a.notDeepEqual(west.terms.map(t => t.offset),east.terms.map(t => t.offset));
  a.equal(result.allocations.find(row => row.station==='north')!.reused,true);
  close(result.allocations.find(row => row.station==='north')!.mass!,2);
});

test('同一批货跨站复述不能算两份共同证据', () => {
  const request={
    stations:[
      {name:'east',problem:station('east'),
        observations:[{arc:'ax',value:.6,weight:1,source:'ship-7'}]},
      {name:'west',problem:station('west'),
        observations:[{arc:'ax',value:.6,weight:1,source:'ship-7'},
          {arc:'by',value:.6,weight:1,source:'w-2'}]},
    ],
    localRidge:.001,rounds:5,evaluations:60,
  };
  const result=crossStationFit(request);
  const cold=result.common.find(row => row.feature==='cold')!;
  a.equal(cold.shareable,false);
  a.equal(cold.reason,'single-station');
  a.deepEqual(result.evidence.sources.duplicated.map(row => row.source),['ship-7']);
  a.deepEqual(result.evidence.sources.duplicated[0].stations,['east','west']);
});

test('同一来源同时含已见与未来读数时两处都不采用', () => {
  const request={
    stations:[
      {name:'east',problem:station('east'),observations:[
        {arc:'ax',value:.6,weight:1,source:'mixed'},
        {arc:'by',value:.6,weight:1,source:'mixed',future:true},
      ]},
      {name:'west',problem:station('west'),observations:docs('w')},
    ],
    localRidge:.001,rounds:3,evaluations:40,
  };
  const result=crossStationFit(request);
  a.deepEqual(result.evidence.sources.quarantined,
    [{source:'mixed',reason:'mixed-horizon',stations:['east']}]);
  a.deepEqual(result.evidence.sources.trained,['w-1','w-2']);
  a.equal(result.evidence.sources.quarantined.length,1);
  const common=result.common.find(row => row.feature==='cold')!;
  a.equal(common.shareable,false);
});

test('地方特征变化只动本场站，公共变化才影响他站', () => {
  const base=threeStations();
  const local={...base,change:{station:'east',feature:'cold',delta:.4,kind:'local'}};
  const own=crossStationFit(local).influence!;
  a.equal(own.moved,'own-station-only');
  a.deepEqual(own.leakage,[]);
  a.equal(own.isolated,true);
  a.ok(Math.abs(own.own.difference!)>1e-6);
  const shared={...base,change:{station:'east',feature:'cold',delta:.4,kind:'common'}};
  const both=crossStationFit(shared).influence!;
  a.equal(both.moved,'all-stations');
  a.deepEqual(both.leakage,['west']);
  a.equal(both.isolated,false);
});

test('无配对观测的场站沿用已验证分配，不借用他站货量', () => {
  const thin=station('thin',1);
  const request={
    stations:[
      {name:'east',problem:station('east')},
      {name:'thin',problem:thin},
      {name:'west',problem:station('west'),observations:docs('w',.6,true)},
    ],
    localRidge:.001,rounds:2,evaluations:20,
  };
  const result=crossStationFit(request);
  a.equal(result.status,'no-fit-material');
  a.equal(result.loss,null);
  a.equal(result.checkpoint.rounds,0);
  a.equal(result.evidence.state,'no-fit-material');
  const east=result.allocations.find(row => row.station==='east')!;
  const thinRow=result.allocations.find(row => row.station==='thin')!;
  a.equal(east.reused,true);
  a.equal(thinRow.reused,true);
  a.equal(east.state,'converged');
  a.equal(thinRow.state,'converged');
  close(east.mass!,2);
  close(thinRow.mass!,2);
  a.equal(result.evidence.improved,false);
});

test('拟合检查点续算与一次跑满相同，前件变化被拒绝', () => {
  const request=threeStations();
  const first=crossStationFit({...request,rounds:4});
  const resumed=crossStationFit(request,first.checkpoint);
  const oneShot=crossStationFit(request);
  a.equal(resumed.checkpoint.rounds,oneShot.checkpoint.rounds);
  a.deepEqual(resumed.checkpoint.common,oneShot.checkpoint.common);
  a.deepEqual(resumed.checkpoint.local,oneShot.checkpoint.local);
  a.throws(()=>crossStationFit({...request,localRidge:.5},first.checkpoint),/前件已改变/);
  const broken=structuredClone(first.checkpoint);
  broken.rounds+=1;
  a.throws(()=>crossStationFit(request,broken),/内容已改变/);
});
